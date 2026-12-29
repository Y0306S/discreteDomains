"""Staggered cache replacement; unfinished inference replays its durable request."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt


def roll(index):
    label = f'replica{index:02}'
    receipt = ROOT / 'processes' / (label + '.json')
    original = rt.load(receipt)
    assert rt.ticks(original['pid']) == original['start_ticks']
    config = rt.load(ROOT / 'query/services' / (label + '.json'))
    config['prompt_cache']['max_bytes'] = 768 * 2**20
    path = HERE / (label + '.cached.json')
    rt.atomic(path, config)
    pause = ROOT / 'query/services/maintenance_pauses' / f'{29300 + index}.pause'
    pause.parent.mkdir(exist_ok=True)
    pause.touch()
    started = time.time()
    replacement_mode = 'idle'
    while True:
        state = rt.health(29300 + index)
        if state.get('ready') and not state.get('busy'):
            # Repeat the check immediately before replacement. An extremely
            # narrow broker race remains stateless and uses its normal failover.
            if not rt.health(29300 + index).get('busy'):
                break
        if time.time() - started > 15:
            # Replica processes execute inference only. The broker keeps every
            # request body/RNG durably, and requeues a disconnected generation.
            # Do not restart the broker or signal any SQL worker. Waiting for
            # old disconnected HTTP handlers can otherwise take many minutes.
            with sqlite3.connect(f'file:{ROOT}/query/services/requests.sqlite?mode=ro', uri=True) as db:
                outstanding = db.execute('SELECT id,body FROM requests WHERE response IS NULL AND error IS NULL').fetchall()
            from qwen_inference_transport import digest
            import json
            for request_id, body_json in outstanding:
                body = json.loads(body_json)
                assert body['request_id'] == request_id
                assert digest({k:v for k,v in body.items() if k != 'request_id'}) == request_id
                assert body['identity'] in config['identities']
            rt.atomic(HERE / (label + '.inference_replay.json'), dict(
                outstanding_request_ids=[row[0] for row in outstanding],
                unchanged_body_rng_verified=True, sql_processes_signalled=False, at=time.time()))
            replacement_mode = 'unfinished_inference_replayed'
            break
        time.sleep(.3)
    assert rt.ticks(original['pid']) == original['start_ticks']
    cmd = Path(f'/proc/{original["pid"]}/cmdline').read_bytes()
    assert str(ROOT / 'services/qwen_inference_server.py').encode() in cmd
    rt.atomic(HERE / (label + '.before.process.json'), original)
    os.kill(original['pid'], signal.SIGTERM)
    for _ in range(300):
        try:
            fields = Path(f'/proc/{original["pid"]}/stat').read_text().rsplit(')',1)[1].split()
            if fields[0] == 'Z':
                break
        except FileNotFoundError:
            break
        time.sleep(.01)
    else:
        raise RuntimeError('Original idle replica did not exit')
    command = [rt.INFER, '-u', str(ROOT / 'services/qwen_inference_server.py'),
               'replica', '--config', str(path)]
    with (ROOT / 'logs' / (label + '.log')).open('ab', buffering=0) as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, env=rt.environment(), start_new_session=True)
    rt.atomic(receipt, dict(pid=process.pid, start_ticks=rt.ticks(process.pid), command=command,
        hostname=socket.gethostname(), at=time.time(), rollout='prompt_cache_768MiB_20261229'))
    for _ in range(600):
        state = rt.health(29300 + index)
        if state.get('ready'):
            assert state['identities'] == config['identities']
            assert state['prompt_cache']['max_bytes'] == 768 * 2**20
            pause.unlink(missing_ok=True)
            return dict(replica=index, status='ready', waited_seconds=time.time()-started,
                        pid=process.pid, cache_max_bytes=768*2**20,
                        replacement_mode=replacement_mode, at=time.time())
        if process.poll() is not None:
            raise RuntimeError(f'Replacement {label} exited; inspect its owned log')
        time.sleep(.5)
    raise RuntimeError(f'Replacement {label} readiness timed out')


def main():
    rt.verify()
    with rt.lock(ROOT / 'locks/cache_rollout.lock'):
        results = []
        # At most two unavailable replicas, always on different GPUs.
        for pair in [(0,3), (6,9), (1,4), (7,10), (2,5), (8,11)]:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for result in pool.map(roll, pair):
                    results.append(result)
                    rt.atomic(HERE / 'cache_rollout.status.json',
                        dict(status='running', replicas=results, at=time.time()))
                    print(rt.canonical(result), flush=True)
        rt.atomic(HERE / 'cache_rollout.status.json',
            dict(status='complete', replicas=results, at=time.time()))


if __name__ == '__main__':
    main()
