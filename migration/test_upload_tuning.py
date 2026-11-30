import concurrent.futures
import contextlib
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from upload_tuning import configure_multipart, configure_network, configure_upload_route, verify_json_object


class MultipartTests(unittest.TestCase):
    def test_mirror_rate_limit_delays_sdk_retry(self):
        import requests
        with patch('huggingface_hub.configure_http_backend') as configure:
            configure_network()
        session = configure.call_args.kwargs['backend_factory']()
        response = SimpleNamespace(status_code=429, headers={'Retry-After':'180'})
        with patch.object(requests.Session, 'request', return_value=response), patch('time.sleep') as sleep, patch('upload_tuning.mirror_gate'):
            self.assertIs(session.request('GET', 'https://hf-mirror.com/api/models/u/r'), response)
            sleep.assert_called_once_with(180)

    def test_exact_git_and_lfs_json_object_verification(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'index.json'; path.write_bytes(b'{"exact":true}')
            raw = path.read_bytes()
            remote = SimpleNamespace(size=len(raw), lfs=None,
                blob_id=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest())
            verify_json_object(remote, path)
            remote.blob_id = 'wrong'
            with self.assertRaises(RuntimeError):verify_json_object(remote, path)
            remote.lfs = SimpleNamespace(sha256=hashlib.sha256(raw).hexdigest())
            verify_json_object(remote, path)
            path.write_bytes(b'{"exact":True}')
            with self.assertRaises(RuntimeError):verify_json_object(remote, path)

    def test_optional_route_only_changes_storage_dns_lookup(self):
        import socket
        original = socket.getaddrinfo
        try:
            with patch('socket.getaddrinfo') as resolve, patch.dict(
                    'os.environ', DISCRETE_HF_UPLOAD_IP='192.0.2.1'):
                # Mock attributes must not look like a prior route wrapper.
                resolve._discrete_original = resolve
                configure_upload_route()
                socket.getaddrinfo('hf-hub-lfs-us-east-1.s3-accelerate.amazonaws.com', 443)
                resolve.assert_called_with('192.0.2.1', 443)
                socket.getaddrinfo('hf-mirror.com', 443)
                resolve.assert_called_with('hf-mirror.com', 443)
            with patch.dict('os.environ', DISCRETE_HF_UPLOAD_IP='not-an-address'):
                with self.assertRaises(ValueError):
                    configure_upload_route()
        finally:
            socket.getaddrinfo = original

    def test_network_timeout_is_applied_to_put_and_completion(self):
        import requests
        with patch('huggingface_hub.configure_http_backend') as configure:
            configure_network()
        session = configure.call_args.kwargs['backend_factory']()
        with patch.object(requests.Session, 'request') as request, patch('upload_tuning.mirror_gate'):
            request.return_value.status_code = 200
            session.request('PUT', 'https://example.invalid/upload')
            self.assertEqual(request.call_args.kwargs['timeout'], (15, 120))
            session.request('POST', 'https://example.invalid/complete', timeout=None)
            self.assertEqual(request.call_args.kwargs['timeout'], (15, 120))
            session.request('GET', 'https://example.invalid/api', timeout=8)
            self.assertEqual(request.call_args.kwargs['timeout'], 8)

    def test_parts_stream_independently_in_order_and_propagate_errors(self):
        from huggingface_hub import lfs, constants
        original = lfs._upload_parts_iteratively
        old_fast = constants.HF_HUB_ENABLE_HF_TRANSFER
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'weights';path.write_bytes(b'abcdefghij')
                @contextlib.contextmanager
                def as_file(**kwargs):
                    with path.open('rb') as stream:
                        yield stream
                op = SimpleNamespace(path_or_fileobj=path, as_file=as_file)
                seen = {};active = 0;peak = 0;lock = threading.Lock()
                def put(method, url, data, **kwargs):
                    nonlocal active,peak
                    with lock:
                        active += 1;peak = max(peak,active)
                    time.sleep(0.02)
                    seen[url] = data.read()
                    with lock:active -= 1
                    return SimpleNamespace(headers={'etag':url})
                with patch.dict('os.environ', DISCRETE_HF_MULTIPART_WORKERS='3'):
                    configure_multipart()
                with patch.object(lfs,'http_backoff',side_effect=put), patch.object(lfs,'hf_raise_for_status'):
                    result = lfs._upload_parts_iteratively(op,['0','1','2'],4)
                self.assertEqual(seen,{'0':b'abcd','1':b'efgh','2':b'ij'})
                self.assertEqual(result,[{'etag':str(i)} for i in range(3)])
                self.assertGreater(peak,1)
                with patch.object(lfs,'http_backoff',side_effect=RuntimeError('fixture')):
                    with self.assertRaises(RuntimeError):
                        lfs._upload_parts_iteratively(op,['0','1'],4)
        finally:
            lfs._upload_parts_iteratively = original
            constants.HF_HUB_ENABLE_HF_TRANSFER = old_fast


if __name__ == '__main__':
    unittest.main()
