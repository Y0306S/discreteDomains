"""Recovery invariants with no production inference or SQL evaluations."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt
import qwen_inference_transport as transport
import query_resource_recovery as recovery
import qwen_inference_server as server
import psycopg


class RuntimeRepairTests(unittest.TestCase):
    def test_broker_replays_disconnected_inference_with_identical_body(self):
        calls = []
        identity = dict(base='test', adapter=None)
        def request(url, body=None, timeout=120):
            if url.endswith('/health'):
                return dict(ready=True, identities=[identity])
            calls.append(copy.deepcopy(body))
            if len(calls) == 1:
                raise ConnectionResetError('replica maintenance')
            return dict(request_id=body['request_id'], identity=identity,
                        text='valid', cuda_rng='new', started_at=time.time())
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, 'http_json', request):
            broker = server.Broker(dict(journal=str(Path(tmp) / 'requests.sqlite'),
                replicas=['http://127.0.0.1:1', 'http://127.0.0.1:2'],
                identities=[identity], task_affinity=True))
            body = dict(identity=identity, task='test', messages=[], settings={}, rng={'seed': 7})
            body['request_id'] = transport.digest(body)
            response = broker.generate(body)
            self.assertEqual(response['text'], 'valid')
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            replay = broker.generate(body)
            self.assertTrue(replay['replayed'])
            self.assertEqual(len(calls), 2)

    def test_contended_database_is_waited_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lease'
            held = rt.lock(path)
            acquired = threading.Event()
            def worker():
                with rt.database_lease(path):
                    acquired.set()
            thread = threading.Thread(target=worker)
            thread.start()
            self.assertFalse(acquired.wait(.1))
            held.close()
            thread.join(4)
            self.assertTrue(acquired.is_set())
            self.assertFalse(thread.is_alive())

    def test_transport_retries_preserve_request_and_rng(self):
        client = transport.SharedQwenClient.__new__(transport.SharedQwenClient)
        client.config = {'request_timeout_seconds': 120}
        client.identity = {'base': 'test', 'adapter': None}
        client.url = 'http://127.0.0.1:1'
        client.state = dict(version=1, identity=client.identity, counter=4, seed=7, cuda_rng='old')
        client.last_response = None
        calls = []
        def request(url, body, timeout):
            calls.append(copy.deepcopy(body))
            if len(calls) < 6:
                raise ConnectionResetError('maintenance disconnect')
            return dict(request_id=body['request_id'], identity=body['identity'], text='valid', cuda_rng='new')
        with patch.dict(sys.modules, torch=types.SimpleNamespace(initial_seed=lambda: 7)), \
                patch.dict(os.environ, ML_SESSION_DIR='test'), \
                patch.object(transport, 'http_json', request), patch.object(transport.time, 'sleep'):
            self.assertEqual(client.complete_messages([], use_s1b_template=False, settings={}), 'valid')
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(body == calls[0] for body in calls))
        self.assertEqual(client.state['counter'], 5)
        self.assertEqual(client.state['cuda_rng'], 'new')

    def test_terminal_temp_error_is_censored_once(self):
        calls = []
        message = ('could not write to file "pg_tblspc/40972/PG_16_202307071/'
                   'pgsql_tmp/temporary_name.p0": No space left on device')
        class Oracle:
            worst_runtime = 65
            def __call__(self, plan, timeout):
                calls.append(plan)
                raise psycopg.errors.DiskFull(message)
        result = recovery.evaluate_query(Oracle(), [1], 50)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['status'], 'query_resource_error')
        self.assertTrue(result['censored'])
        self.assertTrue(result['runtime_is_penalty'])
        self.assertEqual(result['runtime'], 65)

    def test_other_disk_failures_and_connection_loss_propagate(self):
        for error in [psycopg.errors.DiskFull('could not extend file "base/1/2": No space left on device'),
                      psycopg.OperationalError('server closed the connection unexpectedly')]:
            class Oracle:
                worst_runtime = 65
                def __call__(self, plan, timeout):
                    raise error
            with self.assertRaises(type(error)):
                recovery.evaluate_query(Oracle(), [1], 50)


if __name__ == '__main__':
    unittest.main()
