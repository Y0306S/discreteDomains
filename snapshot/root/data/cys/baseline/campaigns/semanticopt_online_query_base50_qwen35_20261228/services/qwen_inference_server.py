"""One verified Qwen replica per GPU, behind a durable host-local request broker."""

import argparse
import base64
from contextlib import contextmanager, nullcontext
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
import time
from urllib.error import URLError

from qwen_inference_transport import (SharedInferenceError, digest, encoded, encode_rng,
                                      http_json, model_identity)


def storage_failure(error):
    return any(message in str(error).lower() for message in
               ('disk quota exceeded', 'database or disk is full', 'unable to open database file',
                # A journal lock is transient storage contention, not a model failure (2026-10-09).
                'database is locked'))


def replica_failure(error):
    """Only stateless generation infrastructure failures may move replicas."""
    if isinstance(error, (URLError, OSError, TimeoutError)):
        return True
    return any(message in str(error).lower() for message in (
        'gpu allocation exhausted; replica requires inspection/restart',
        'gpu execution failed; replica requires inspection/restart',
        'cuda out of memory', 'connectionreseterror', 'connectionrefusederror',
        'remotedisconnected', 'remote end closed connection', 'urlerror',
        'connection reset by peer', 'connection refused', 'timed out',
        'cuda error:', 'cuda driver error:', 'no verified full-context replica is available'))


class Replica:
    def __init__(self, config):
        import torch
        from transformers import AutoTokenizer
        from hf_qwen_client import HuggingFaceQwenClient

        os.environ.pop("ML_QWEN_POOL_CONFIG", None)
        self.lock = threading.Lock()
        self.config = config
        self.identities = config["identities"]
        self.name = config["name"]
        self.failed = None
        self.completed = 0
        self.forwarded = 0
        self.client = HuggingFaceQwenClient(config["base"], config.get("adapter"))
        if 'text_split_layer' in config or 'text_layer_splits' in config:
            count = json.loads((Path(config['base'])/'config.json').read_text())['text_config']['num_hidden_layers']
            splits = config.get('text_layer_splits', [config.get('text_split_layer')])
            if (torch.cuda.device_count() != len(splits)+1 or
                    splits != sorted(set(splits)) or not all(0 < split < count for split in splits)):
                raise SharedInferenceError('Text sharding requires ordered interior splits and one GPU per partition')
            last = len(splits)
            self.client.device_map = {'model.visual': 0, 'model.language_model.embed_tokens': 0,
                'model.language_model.rotary_emb': 0, 'model.language_model.norm': last, 'lm_head': last,
                **{f'model.language_model.layers.{i}': sum(i >= split for split in splits) for i in range(count)}}
        for device in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(config["memory_gib"] * 2**30 / total, device)
        self.client._ensure_loaded()
        if config.get('cpu_embeddings'):
            # Embedding lookup only copies saved rows: CPU/GPU results are
            # bit-identical. Keep inputs/logits/sampling on GPU 0 and transfer
            # the much smaller lookup output instead of the entire table.
            from accelerate.hooks import remove_hook_from_module
            embedding = self.client._model.get_input_embeddings()
            remove_hook_from_module(embedding)
            embedding.cpu()
            original_forward = embedding.forward
            def cpu_lookup(input_ids):
                return original_forward(input_ids.to('cpu')).to('cuda:0')
            embedding.forward = cpu_lookup
            self.client.input_device = torch.device('cuda:0')
        self.placement = dict(visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                              embedding_device=str(self.client._model.get_input_embeddings().weight.device),
                              language_devices=sorted({str(p.device) for name,p in self.client._model.named_parameters() if 'visual' not in name}))
        expected = sorted(([ 'cpu' ] if config.get('cpu_embeddings') else []) + [f'cuda:{i}' for i in range(torch.cuda.device_count())])
        if self.placement['embedding_device'] != ('cpu' if config.get('cpu_embeddings') else 'cuda:0') or self.placement['language_devices'] != expected:
            raise SharedInferenceError('Language model differs from its assigned GPU placement: '+str(self.placement))
        if config.get('prompt_cache', {}).get('enabled'):
            from prompt_kv_cache import PromptKVCache
            self.client.prompt_kv_cache = PromptKVCache(
                max_bytes=int(config['prompt_cache']['max_bytes']),
                min_tokens=int(config['prompt_cache'].get('min_tokens', 128)))
        verified = model_identity(config["base"], config.get("adapter"))
        if verified not in self.identities:
            raise SharedInferenceError("Loaded model differs from the pinned service identity")
        self.adapter_tokenizer = self.client._tokenizer
        self.base_tokenizer = AutoTokenizer.from_pretrained(config["base"], trust_remote_code=True)
        if self.base_tokenizer.pad_token_id is None:
            self.base_tokenizer.pad_token = self.base_tokenizer.eos_token
        for identity in self.identities:
            if identity != model_identity(config["base"], identity["adapter"]):
                raise SharedInferenceError("Service model/tokenizer fingerprint changed")
            if identity["adapter"] not in (None, config.get("adapter")):
                raise SharedInferenceError("This replica supports only its verified adapter and untouched base")

    def health(self):
        verification = self.client.adapter_verification
        return {"ready": self.failed is None, "name": self.name, "identities": self.identities,
                "adapter_verifications": [verification] if verification else [],
                "completed": self.completed, "busy": self.lock.locked(), "error": self.failed,
                "local_max_input_tokens": self.config['max_input_tokens'],
                "context_forwarded": self.forwarded,
                "placement": self.placement,
                "gpu_admission": self.config.get('gpu_admission'),
                "prompt_cache": self.config.get('prompt_cache', {'enabled': False})}

    def input_tokens(self, body):
        from hf_qwen_client import render_s1b_prompt
        tokenizer = self.adapter_tokenizer if body['identity']['adapter'] else self.base_tokenizer
        thinking = body['settings']['enable_thinking']
        if body['use_s1b_template'] and not thinking:
            prompt = render_s1b_prompt(tokenizer, body['messages'])
        else:
            prompt = tokenizer.apply_chat_template(body['messages'], tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking)
        return len(tokenizer.encode(prompt))

    def forward_long_context(self, body, tokens):
        """Route an intact request to a full-context GPU; never truncate it."""
        urls = self.config['context_fallback_urls']
        start = self.forwarded % len(urls)
        ready = []
        for url in urls[start:] + urls[:start]:
            try:
                health = http_json(url+'/health', timeout=3)
            except Exception:
                continue
            if health.get('ready') and body['identity'] in health.get('identities', []):
                ready.append(url)
                if not health.get('busy'):
                    break
        if not ready:
            raise SharedInferenceError('No verified full-context replica is available')
        response = http_json(ready[-1]+'/generate', body, timeout=3600)
        self.forwarded += 1
        self.completed += 1
        return dict(response, context_forwarded_from=self.name, routing_input_tokens=tokens)

    @contextmanager
    def gpu_admission(self, body, client):
        """Share ordinary requests; give long prefills exclusive GPU admission.

        flock is process-wide and automatically released after an exit. Every
        replica on the physical GPU uses the same file, including after recovery.
        This changes scheduling only, never messages, sampling, or context size.
        """
        policy = self.config.get('gpu_admission')
        if not policy:
            yield 0.0
            return
        from hf_qwen_client import render_s1b_prompt
        tokenizer = client._tokenizer
        if body['use_s1b_template'] and not client.enable_thinking:
            prompt = render_s1b_prompt(tokenizer, body['messages'])
        else:
            prompt = tokenizer.apply_chat_template(body['messages'], tokenize=False,
                add_generation_prompt=True, enable_thinking=client.enable_thinking)
        tokens = len(tokenizer.encode(prompt))
        if tokens > self.config['max_input_tokens']:
            raise SharedInferenceError('Full conversation exceeds the validated service context; no truncation performed')
        path = Path(policy['lock_file'])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as lock:
            started = time.monotonic()
            exclusive = tokens > int(policy['shared_max_input_tokens'])
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield time.monotonic() - started
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def generate(self, body):
        import torch

        with self.lock:
            if self.failed:
                raise SharedInferenceError(self.failed)
            if body.get("identity") not in self.identities:
                raise SharedInferenceError("Model identity mismatch")
            expected = digest({k: v for k, v in body.items() if k != "request_id"})
            if expected != body.get("request_id"):
                raise SharedInferenceError("Request digest mismatch")
            settings = body["settings"]
            if (set(settings) != {"temperature", "max_new_tokens", "top_p", "top_k", "enable_thinking"}
                    or not 1 <= int(settings["max_new_tokens"]) <= self.config["max_new_tokens"]):
                raise SharedInferenceError("Generation settings exceed the validated service envelope")
            if self.config.get('context_fallback_urls'):
                tokens = self.input_tokens(body)
                if tokens > self.config.get('fallback_max_input_tokens', 32768):
                    raise SharedInferenceError('Full conversation exceeds the validated service context; no truncation performed')
                if tokens > self.config['max_input_tokens']:
                    return self.forward_long_context(body, tokens)
            started = time.time()
            client = self.client
            for key, value in settings.items():
                setattr(client, key, value)
            use_adapter = body["identity"]["adapter"] is not None
            client.adapter_path = self.config.get("adapter") if use_adapter else None
            client._tokenizer = self.adapter_tokenizer if use_adapter else self.base_tokenizer
            client.max_input_tokens = self.config["max_input_tokens"]
            context = client._model.disable_adapter() if self.config.get("adapter") and not use_adapter else nullcontext()
            try:
                devices=list(range(torch.cuda.device_count()))
                # Generation moves final logits to the input device before sampling.
                sampling_device=client._device().index
                with self.gpu_admission(body, client) as admission_wait, torch.random.fork_rng(devices=devices), context:
                    torch.manual_seed(int(body["rng"]["seed"]))
                    state = body["rng"].get("cuda_rng")
                    if state:
                        torch.cuda.set_rng_state(torch.tensor(list(base64.b64decode(state, validate=True)),
                                                             dtype=torch.uint8), sampling_device)
                    for device in devices:torch.cuda.reset_peak_memory_stats(device)
                    text = client.complete_messages(body["messages"],
                        use_s1b_template=body["use_s1b_template"])
                    cuda_rng = encode_rng(torch.cuda.get_rng_state(sampling_device))
                    peak = max(torch.cuda.max_memory_reserved(device) for device in devices) / 2**30
                    # Release transient blocks before another process acquires
                    # exclusive long-context admission on the same GPU.
                    torch.cuda.empty_cache()
            except RuntimeError as exc:
                if not isinstance(exc, torch.cuda.OutOfMemoryError) and not replica_failure(exc):
                    raise
                import traceback
                traceback.print_exc()
                self.failed = ("GPU allocation exhausted; replica requires inspection/restart"
                               if isinstance(exc, torch.cuda.OutOfMemoryError) else
                               "GPU execution failed; replica requires inspection/restart")
                raise SharedInferenceError(self.failed) from exc
            self.completed += 1
            result = {"request_id": body["request_id"], "identity": body["identity"], "text": text,
                      "cuda_rng": cuda_rng, "replica": self.name, "started_at": started,
                      "finished_at": time.time(), "peak_reserved_gib": peak,
                      "gpu_admission_wait_seconds": admission_wait,
                      "generation": client.last_generation}
            return result


class Broker:
    def __init__(self, config):
        self.config = config
        self.lock = threading.Lock()
        self.health_lock = threading.Lock()
        self.health_cached = None
        self.health_cached_at = 0
        self.pending = {}
        # More coordinators than queue slots used to fail healthy requests with
        # queue.Full. Cover the entire 200-task campaign, including 88 workers.
        self.queue = queue.Queue(maxsize=256)
        self.task_routes = {}
        self.replica_queues = {}
        self.active_urls = set()
        # Wait for a concurrent reader instead of failing after SQLite's default 5 s.
        self.db = sqlite3.connect(config["journal"], check_same_thread=False, timeout=120)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS requests "
                        "(id TEXT PRIMARY KEY, body TEXT NOT NULL, response TEXT, error TEXT, created REAL)")
        self.db.commit()
        self.replica_health = []
        for url in config["replicas"]:
            try:
                health = http_json(url + "/health", timeout=10)
            except (URLError, OSError, TimeoutError):
                health = {'ready': False}
            if health.get('identities') is not None and health.get("identities") != config["identities"]:
                raise SharedInferenceError("Replica readiness/identity verification failed")
            self.replica_health.append(health)
            self.replica_queues[url] = queue.Queue(maxsize=256)
            threading.Thread(target=self.worker, args=(url,), daemon=True).start()

    def maintenance_paused(self, url):
        directory = Path(self.config['journal']).parent / 'maintenance_pauses'
        return (directory / (url.rsplit(':',1)[-1] + '.pause')).exists()

    def health(self):
        # Coalesce the startup burst from CPU coordinators. Without this, each
        # caller fans out to every replica and healthy workers time out.
        with self.health_lock:
            if self.health_cached is not None and time.monotonic()-self.health_cached_at < 2:
                return self.health_cached
            result=self._health()
            self.health_cached=result
            self.health_cached_at=time.monotonic()
            return result

    def _health(self):
        current = []
        for url in self.config['replicas']:
            try:
                current.append(http_json(url + '/health', timeout=2))
            except Exception:
                current.append({'ready': False})
        return {"ready": any(row.get('ready') for row in current), "identities": self.config["identities"],
                "adapter_verifications": next((row['adapter_verifications'] for row in current
                    if row.get('ready') and row.get('identities') == self.config['identities']), []),
                "task_affinity": bool(self.config.get('task_affinity')),
                "replicas": len(self.config["replicas"]),
                "healthy_replicas": sum(bool(row.get('ready')) for row in current),
                "degraded": not all(row.get('ready') for row in current),
                "queued": (sum(q.qsize() for q in self.replica_queues.values())
                           if self.config.get('task_affinity') else self.queue.qsize()),
                'replica_health': current}

    def add_replica(self, url):
        if not isinstance(url, str) or not url.startswith('http://127.0.0.1:'):
            raise SharedInferenceError('Only a local verified replica can join')
        health = http_json(url + '/health', timeout=10)
        if not health.get('ready') or health.get('identities') != self.config['identities']:
            raise SharedInferenceError('Handoff replica readiness/identity verification failed')
        with self.lock:
            if url not in self.config['replicas']:
                self.config['replicas'].append(url)
                self.replica_health.append(health)
                self.replica_queues[url] = queue.Queue(maxsize=256)
                threading.Thread(target=self.worker, args=(url,), daemon=True).start()
        return {'added': url, 'replicas': len(self.config['replicas'])}

    def requeue_generation(self, body, result):
        """Retry only a failed inference request, preserving its entire body/RNG."""
        if self.config.get('task_affinity'):
            failed = set(result.get('failed_replicas', []))
            choices = [u for u in self.config.get('fallback_replicas', self.config['replicas']) if u not in failed]
            if not choices:
                choices = [u for u in self.config['replicas'] if u not in failed]
            if not choices:
                raise SharedInferenceError('All inference replicas failed the same request')
            target = min(choices, key=lambda u: self.replica_queues[u].qsize())
            self.task_routes[body['task']] = target
            self.replica_queues[target].put_nowait((body, result))
        else:
            self.queue.put_nowait((body, result))

    def worker(self, url):
        while True:
            if self.maintenance_paused(url):
                threading.Event().wait(.1)
                continue
            # An unavailable replica must not drain the shared queue into errors.
            # Stateless failed generations move intact to another replica.
            try:
                health = http_json(url + '/health', timeout=2)
                ready = (health.get('ready')
                         and health.get('identities') == self.config['identities'])
            except Exception:
                ready = False
            if not ready:
                threading.Event().wait(1)
                continue
            try:
                body, result = (self.replica_queues[url] if self.config.get('task_affinity')
                                else self.queue).get(timeout=1)
            except queue.Empty:
                continue
            work_queue = self.replica_queues[url] if self.config.get('task_affinity') else self.queue
            if self.maintenance_paused(url):
                work_queue.put_nowait((body, result))
                work_queue.task_done()
                continue
            if url in result.get('failed_replicas', []):
                self.requeue_generation(body, result)
                work_queue.task_done()
                threading.Event().wait(.05)
                continue
            retry = False
            try:
                with self.lock:
                    self.active_urls.add(url)
                response = http_json(url + "/generate", body, timeout=3600)
                response["queue_wait_seconds"] = response["started_at"] - result["enqueued_at"]
                with self.lock:
                    self.db.execute("UPDATE requests SET response=?, error=NULL WHERE id=?",
                                    (encoded(response).decode(), body["request_id"]))
                    self.db.commit()
                result["response"] = response
            except Exception as exc:
                if replica_failure(exc):
                    # Nothing in this service executes SQL. Reuse the exact
                    # request/seed, never persist a model response that failed.
                    result.setdefault('failed_replicas', []).append(url)
                    if len(set(result['failed_replicas'])) < len(self.config['replicas']):
                        try:
                            with self.lock:
                                self.db.execute('CREATE TABLE IF NOT EXISTS replica_failovers '
                                                '(id TEXT, replica TEXT, error TEXT, at REAL)')
                                self.db.execute('INSERT INTO replica_failovers VALUES (?,?,?,?)',
                                                (body['request_id'], url, repr(exc), time.time()))
                                self.db.commit()
                            self.requeue_generation(body, result)
                            retry = True
                            continue
                        except Exception as persistence_error:
                            exc = persistence_error
                result["error"] = f"{type(exc).__name__}: {exc}"
                with self.lock:
                    try:
                        self.db.rollback()
                        self.db.execute("UPDATE requests SET error=? WHERE id=?",
                                        (result["error"], body["request_id"]))
                        self.db.commit()
                    except sqlite3.Error as persistence_error:
                        self.db.rollback()
                        result['error'] += f'; journal write failed: {persistence_error}'
            finally:
                with self.lock:
                    self.active_urls.discard(url)
                if not retry:
                    result["event"].set()
                work_queue.task_done()

    def generate(self, body):
        request_id = body.get("request_id")
        if digest({k: v for k, v in body.items() if k != "request_id"}) != request_id:
            raise SharedInferenceError("Request digest mismatch")
        if body.get("identity") not in self.config["identities"]:
            raise SharedInferenceError("Unregistered model identity")
        data = encoded(body).decode()
        with self.lock:
            saved = self.db.execute("SELECT body,response,error FROM requests WHERE id=?", (request_id,)).fetchone()
            if saved:
                if saved[0] != data:
                    raise SharedInferenceError("Request ID reused with different content")
                if saved[1]:
                    return dict(json.loads(saved[1]), replayed=True)
                pending = self.pending.get(request_id, {})
                error = saved[2] or pending.get('error')
                if error:
                    if not storage_failure(error) and not replica_failure(error):
                        raise SharedInferenceError(error)
                    # A quota outage must not permanently poison this deterministic request.
                    self.db.execute('CREATE TABLE IF NOT EXISTS request_recoveries '
                                    '(id TEXT, error TEXT, recovered REAL)')
                    self.db.execute('INSERT INTO request_recoveries VALUES (?,?,?)',
                                    (request_id, error, time.time()))
                    self.db.execute('UPDATE requests SET error=NULL WHERE id=?', (request_id,))
                    self.db.commit()
                    self.pending.pop(request_id, None)
            else:
                self.db.execute("INSERT INTO requests VALUES (?,?,NULL,NULL,?)", (request_id, data, time.time()))
                self.db.commit()
            if request_id not in self.pending:
                result = {"event": threading.Event(), "enqueued_at": time.time()}
                if self.config.get('task_affinity'):
                    # Prefer the task's cache owner only when it is no busier
                    # than the least-loaded replica. Old routes include finished
                    # tasks and cannot represent current queue pressure.
                    task = body['task']
                    url = self.task_routes.get(task)
                    loads = {u: q.qsize() + int(u in self.active_urls)
                             for u, q in self.replica_queues.items()
                             if not self.maintenance_paused(u)}
                    if not loads:
                        raise SharedInferenceError('All replicas are paused for maintenance')
                    best = min(loads, key=loads.get)
                    if url not in loads or loads[url] > loads[best]:
                        url = best
                    self.task_routes[task] = url
                    self.replica_queues[url].put_nowait((body, result))
                else:
                    self.queue.put_nowait((body, result))
                self.pending[request_id] = result
            result = self.pending[request_id]
        result["event"].wait()
        if "error" in result:
            raise SharedInferenceError(result["error"])
        with self.lock:
            self.pending.pop(request_id, None)
        return result["response"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        data = encoded(payload)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        self.reply(200, self.server.service.health()) if self.path == "/health" else self.reply(404, {"error": "unknown path"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.path not in ('/generate', '/add_replica') or not 0 < length <= 8 * 1024**2:
                raise ValueError("Invalid request path/size")
            body = json.loads(self.rfile.read(length))
            if self.path == '/add_replica':
                if not isinstance(self.server.service, Broker):
                    raise ValueError('Only the broker accepts replica registration')
                result = self.server.service.add_replica(body['url'])
            else:
                result = self.server.service.generate(body)
            self.reply(200, result)
        except Exception as exc:
            self.reply(503, {"error": f"{type(exc).__name__}: {exc}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("replica", "broker"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.role == 'replica':
        if config.get('cuda_allocator'):
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = config['cuda_allocator']
        devices=config.get('gpu_devices',config.get('gpu_pair'))
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str,devices)) if devices else str(config['gpu'])
        os.environ['HF_QWEN_DEVICE_MAP'] = 'auto' if devices else 'cuda:0'
    os.sched_setaffinity(0, config["cpus"])
    lock = args.config.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Bind first so a conflicting port cannot waste a model load or acquire the wrong service.
    ThreadingHTTPServer.request_queue_size = 128
    server = ThreadingHTTPServer(("127.0.0.1", config["port"]), Handler)
    server.service = Replica(config) if args.role == "replica" else Broker(config)
    print(json.dumps({"role": args.role, "pid": os.getpid(), "port": config["port"],
                      "health": server.service.health()}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
