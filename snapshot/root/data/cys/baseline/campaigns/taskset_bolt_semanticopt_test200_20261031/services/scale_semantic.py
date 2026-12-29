"""Add the authorized SemanticOPT replicas without restarting campaign workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from campaign_io import require_live_gates, sha, verify_campaign
from qwen_inference_transport import digest, http_json

NAMES = {'1a': (1, 19111, 0), '1b': (1, 19112, 1),
         '2a': (2, 19121, 2), '2b': (2, 19122, 3)}


def write(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def health(name):
    return http_json('http://127.0.0.1:%d/health' % NAMES[name][1], timeout=5)


def launch(names):
    verify_campaign(ROOT)
    require_live_gates(ROOT)
    settings = json.loads((ROOT / 'settings.json').read_text())
    rows = []
    for name in names:
        gpu, port, cpu = NAMES[name]
        config = copy.deepcopy(json.loads((ROOT / 'services/semantic3.json').read_text()))
        config.update(name='TaskSet.SemanticOpt.gpu' + name, gpu=gpu, port=port,
                      cpus=[cpu], memory_gib=32)
        config_path = ROOT / f'services/semantic{name}.json'
        record = ROOT / f'services/semantic{name}.process.json'
        if record.exists():
            old = json.loads(record.read_text())
            try:
                cmd = Path('/proc/%d/cmdline' % old['pid']).read_bytes()
            except FileNotFoundError:
                cmd = b''
            if str(config_path).encode() in cmd:
                rows.append(dict(name=name, status='already_launched', **old))
                continue
            raise RuntimeError('Previous replica exited; inspect before retrying: ' + name)
        write(config_path, config)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_QWEN_DEVICE_MAP='cuda:0',
                   ML_QWEN_POOL_CONFIG='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   PYTHONPATH='/root/data/cys/baseline/artifacts/taskset_llm_fsbo_test200_20261031/inference_deps')
        with (ROOT / f'logs/semantic{name}.log').open('a') as log:
            proc = subprocess.Popen([settings['inference_python'], '-u',
                str(ROOT / 'code/qwen_inference_server.py'), 'replica', '--config', str(config_path)],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        row = dict(pid=proc.pid, gpu=gpu, port=port, memory_cap_gib=32, started=time.time())
        write(record, row)
        rows.append(dict(name=name, **row))
    return rows


def probe(names):
    with sqlite3.connect('file:' + str(ROOT / 'services/requests.sqlite') + '?mode=ro',
                         uri=True, timeout=30) as db:
        row = db.execute('SELECT body FROM requests ORDER BY length(body) DESC LIMIT 1').fetchone()
    if row is None:
        raise RuntimeError('No real production prompt available for validation')
    original = json.loads(row[0])
    original['run_id'] += ':gpu-packing-validation'
    original['request_id'] = digest({k: v for k, v in original.items() if k != 'request_id'})
    expected = json.loads((ROOT / 'services/semantic3.json').read_text())['identities']
    for name in names:
        h = health(name)
        if (not h.get('ready') or h.get('identities') != expected
                or not h.get('adapter_verifications')
                or not all(v.get('all_tensors_exact') for v in h['adapter_verifications'])):
            raise RuntimeError('Replica identity/adapter verification failed: ' + name)

    def run(name):
        reply = http_json('http://127.0.0.1:%d/generate' % NAMES[name][1], original, timeout=600)
        if (reply.get('identity') != original['identity'] or not reply.get('text')
                or reply['peak_reserved_gib'] > 32):
            raise RuntimeError('Live generation failed validation: ' + name)
        output = ROOT / f'evidence/gpu_packing_{name}.json'
        write(output, reply)
        return dict(name=name, passed=True, peak_reserved_gib=reply['peak_reserved_gib'],
                    generation_seconds=reply['finished_at']-reply['started_at'],
                    generation=reply.get('generation'), evidence=str(output))

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(run, names))
    report = dict(passed=True, concurrent_replicas=names,
                  production_prompt_characters=sum(len(m.get('content', '')) for m in original['messages']),
                  settings=original['settings'], results=results, finished=time.time())
    write(ROOT / 'evidence/gpu_packing_validation.json', report)
    return report


def register(names):
    report = json.loads((ROOT / 'evidence/gpu_packing_validation.json').read_text())
    if not report['passed'] or not set(names) <= set(report['concurrent_replicas']):
        raise RuntimeError('Concurrent live validation required before registration')
    rows = []
    for name in names:
        if not health(name).get('ready'):
            raise RuntimeError('Replica not healthy: ' + name)
        rows.append(http_json('http://127.0.0.1:19020/add_replica',
                              {'url': 'http://127.0.0.1:%d' % NAMES[name][1]}, timeout=30))
    # Persist the membership as a hash-chained resource revision. The original
    # protocol/campaign identity remains the one used by every task ledger.
    signature = verify_campaign(ROOT)
    config_path = ROOT / 'services/broker.json'
    config = json.loads(config_path.read_text())
    urls = ['http://127.0.0.1:%d' % NAMES[name][1] for name in names]
    if any(url not in config['replicas'] for url in urls):
        before = sha(config_path)
        backup = ROOT / 'evidence/broker.before_gpu_packing.json'
        if not backup.exists():
            shutil.copy2(config_path, backup)
        config['replicas'] += [url for url in urls if url not in config['replicas']]
        payload = (json.dumps(config, indent=2) + '\n').encode()
        after = hashlib.sha256(payload).hexdigest()
        path = ROOT / 'maintenance_revisions.json'
        revisions = json.loads(path.read_text())
        revisions['revisions'].append(dict(id='resource-gpu-packing-20261031', at=time.time(),
            reason='User-authorized two SemanticOPT replicas each on released GPUs 1 and 2',
            protocol_sha256=sha(ROOT / 'protocol.json'), protocol_changed=False,
            backup=str(backup), validation=str(ROOT / 'evidence/gpu_packing_validation.json'),
            files={'services/broker.json': {'before': before, 'after': after}}))
        write(config_path, config)
        write(path, revisions)
        if verify_campaign(ROOT) != signature:
            raise RuntimeError('Resource revision changed campaign identity')
    result = dict(registered=rows, health=http_json('http://127.0.0.1:19020/health', timeout=30),
                  timestamp=time.time())
    write(ROOT / 'services/gpu_packing_registration.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch', 'health', 'probe', 'register'])
    parser.add_argument('names', nargs='+', choices=list(NAMES))
    args = parser.parse_args()
    with (ROOT / 'services/gpu_packing_operator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'health':
            result = {name: health(name) for name in args.names}
        else:
            result = globals()[args.action](args.names)
        print(json.dumps(result, indent=2), flush=True)
