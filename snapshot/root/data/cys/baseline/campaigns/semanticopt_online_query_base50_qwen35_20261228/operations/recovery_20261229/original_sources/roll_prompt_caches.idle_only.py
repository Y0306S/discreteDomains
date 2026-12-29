"""Rolling, idle-only service replacement; retain the model and request protocol."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import socket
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
    while True:
        state = rt.health(29300 + index)
        if state.get('ready') and not state.get('busy'):
            # Repeat the check immediately before replacement. An extremely
            # narrow broker race remains stateless and uses its normal failover.
            if not rt.health(29300 + index).get('busy'):
                break
        if time.time() - started > 1800:
            pause.unlink(missing_ok=True)
            return dict(replica=index, status='deferred_busy', at=time.time())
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
                        pid=process.pid, cache_max_bytes=768*2**20, at=time.time())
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
