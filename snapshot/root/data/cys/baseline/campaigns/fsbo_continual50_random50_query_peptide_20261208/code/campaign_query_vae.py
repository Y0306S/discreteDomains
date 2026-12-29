"""Frozen author inference: per-vector seeds, balanced replicas, bounded failover.

Only inference is retried. This module cannot issue SQL or oracle calls.
"""
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class QueryVAEBackend:
    def __init__(self, manifest, task, fallback, seed=123, timeout=180):
        self.manifest = json.loads(Path(manifest).read_text())
        if self.manifest['domain'] != 'ceb_query_runtime':
            raise ValueError('Expected a query VAE pool')
        self.endpoints = [w['url'] for w in self.manifest['workers']]
        if not self.endpoints:
            raise ValueError('No inference endpoints')
        self.token = Path(self.manifest['token_file']).read_text().strip()
        self.task, self.fallback, self.seed = task, list(fallback), int(seed)
        self.timeout, self.decode_index = timeout, 0
        self.offset = int.from_bytes(hashlib.sha256(task.encode()).digest()[:4], 'big') % len(self.endpoints)
        self.metrics = []
        self.lock = threading.Lock()

    def _request(self, index, op, seed, **values):
        payload = json.dumps(dict(values, op=op, seed=int(seed)), allow_nan=False).encode()
        attempts = []
        for attempt in range(min(2, len(self.endpoints))):
            endpoint = self.endpoints[(self.offset+index+attempt) % len(self.endpoints)]
            request = urllib.request.Request(endpoint+'/inference', data=payload,
                headers={'Content-Type':'application/json', 'Authorization':'Bearer '+self.token})
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                if 'error' in result:
                    raise ValueError('Inference rejected request: '+str(result['error']))
                with self.lock:
                    self.metrics.append(dict(op=op,endpoint=endpoint,attempt=attempt,
                        elapsed_seconds=time.monotonic()-started,timing=result.get('timing'),prior_errors=attempts))
                return result
            except urllib.error.HTTPError:
                raise
            except (TimeoutError, ConnectionError, urllib.error.URLError, OSError) as exc:
                # Replaying a frozen seeded inference request is safe; SQL
                # measurements have separate durable receipts and no retry here.
                attempts.append(dict(endpoint=endpoint,error=repr(exc),seconds=time.monotonic()-started))
        raise RuntimeError('Frozen VAE inference failed after bounded failover: '+json.dumps(attempts))

    def encode(self, plans):
        # Plans have already passed the stable native-tree validation. Avoid a
        # second native re-encoding whose tie order differs between replicas.
        return self._request(0,'encode_mean',123,plans=plans)['z']

    def decode(self, vectors, seed=None):
        if not vectors: return []
        if seed is None:
            seed = self.seed+self.decode_index
            self.decode_index += 1
        def one(pair):
            index, vector = pair
            result = self._request(index,'decode',(int(seed)+index)%(2**31-1),
                z=[vector],task=self.task,fallback=self.fallback)
            if len(result['rows']) != 1:
                raise ValueError('Invalid singleton decode response')
            return dict(result['rows'][0],inference_seed=(int(seed)+index)%(2**31-1))
        with ThreadPoolExecutor(max_workers=min(4,len(self.endpoints),len(vectors))) as executor:
            return list(executor.map(one,enumerate(vectors)))
