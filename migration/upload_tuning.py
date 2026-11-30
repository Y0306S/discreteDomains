"""Bounded concurrent LFS parts with independent streaming file handles."""
import os
from pathlib import Path


def configure_upload_route():
    """Optional process-local DNS route; preserve the signed URL and TLS name."""
    import ipaddress
    import socket
    address = os.environ.get('DISCRETE_HF_UPLOAD_IP')
    if not address:
        return
    ipaddress.ip_address(address)
    host = 'hf-hub-lfs-us-east-1.s3-accelerate.amazonaws.com'
    original = getattr(socket.getaddrinfo, '_discrete_original', socket.getaddrinfo)

    def routed(name, *args, **kwargs):
        return original(address if name == host else name, *args, **kwargs)

    routed._discrete_original = original
    socket.getaddrinfo = routed


def configure_network():
    """Bound every Hub request, including LFS PUT and completion requests."""
    import requests
    from huggingface_hub import configure_http_backend
    configure_upload_route()
    connect = float(os.environ.get('DISCRETE_HF_CONNECT_TIMEOUT', '15'))
    read = float(os.environ.get('DISCRETE_HF_READ_TIMEOUT', '120'))
    if connect <= 0 or read <= 0:
        raise ValueError('Network timeouts must be positive')

    class BoundedSession(requests.Session):
        def request(self, method, url, **kwargs):
            if kwargs.get('timeout') is None:
                kwargs['timeout'] = (connect, read)
            return super().request(method, url, **kwargs)

    configure_http_backend(backend_factory=BoundedSession)


def configure_multipart():
    configure_network()
    workers = int(os.environ.get('DISCRETE_HF_MULTIPART_WORKERS', '4'))
    if not 0 <= workers <= 8:
        raise ValueError('Multipart upload workers must be between 0 and 8')
    if workers == 0:
        return
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import constants, lfs
    if getattr(lfs._upload_parts_iteratively, '_discrete_parallel', False):
        return
    original = lfs._upload_parts_iteratively

    def parallel(operation, sorted_parts_urls, chunk_size):
        if len(sorted_parts_urls) < 2 or not isinstance(operation.path_or_fileobj, (str, Path)):
            return original(operation, sorted_parts_urls, chunk_size)

        def one(pair):
            index, url = pair
            # Never share a seek cursor between threads. The slice and retry
            # semantics match the pinned Hub implementation for each part.
            with operation.as_file(with_tqdm=False) as stream:
                with lfs.SliceFileObj(stream, seek_from=chunk_size*index,
                                      read_limit=chunk_size) as part:
                    response = lfs.http_backoff('PUT', url, data=part,
                        retry_on_status_codes=(500, 502, 503, 504))
                    lfs.hf_raise_for_status(response)
                    return response.headers

        with ThreadPoolExecutor(max_workers=min(workers, len(sorted_parts_urls))) as executor:
            # map preserves part order, required by the multipart completion API.
            return list(executor.map(one, enumerate(sorted_parts_urls)))

    parallel._discrete_parallel = True
    lfs._upload_parts_iteratively = parallel
    constants.HF_HUB_ENABLE_HF_TRANSFER = False
