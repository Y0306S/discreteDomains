"""One-shot per-host handoff after the ORPO+FSBO CPU pool has finished."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'services'))
from campaign_io import require_live_gates, verify_campaign
from released_cpu_worker import CPUS, OFFSETS

SOURCE = Path('/root/data/cys/baseline/artifacts/taskset_llm_fsbo_test200_20261031')


def write(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=list(CPUS), required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    settings = json.loads((ROOT / 'settings.json').read_text())
    pool = settings['cpu_pools'][args.host]
    if socket.gethostname() != pool['hostname']:
        raise RuntimeError('Wrong CPU host')
    verify_campaign(ROOT)
    require_live_gates(ROOT)
    quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
    if quota != 'max' and int(quota)/int(period) != pool['quota']:
        raise RuntimeError('CPU quota changed; allocation requires review')
    if not set(CPUS[args.host]) <= os.sched_getaffinity(0):
        raise RuntimeError('Requested CPU affinity is unavailable')
    plan = dict(host=args.host, additional_workers=len(CPUS[args.host]),
                existing_workers=pool['max_new_workers'], cpus=CPUS[args.host],
                total_workers=pool['max_new_workers']+len(CPUS[args.host]),
                trigger='source host pool finished with no failed task markers',
                quota=pool['quota'], reserve=pool['reserve_cores'])
    if args.plan:
        print(json.dumps(plan), flush=True)
        return
    lock = (ROOT / f'services/released_cpu_handoff.{args.host}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = ROOT / f'services/released_cpu_handoff.{args.host}.json'
    if record.exists() and json.loads(record.read_text()).get('state') == 'complete':
        print(record.read_text(), flush=True)
        return
    state = dict(plan, state='waiting', supervisor_pid=os.getpid(), started=time.time())
    write(record, state)
    source_pool = 'machine2' if args.host == 'LLMOptimizer2' else 'machine4'
    while True:
        status = json.loads((SOURCE / f'workers/{source_pool}.pool.json').read_text())
        if status.get('state') == 'failed':
            state.update(state='blocked', reason='Source pool failed; inspect saved results')
            write(record, state)
            return
        if status.get('state') == 'finished':
            if list((SOURCE / 'dispatch').glob('*.failed.json')):
                state.update(state='blocked', reason='Source has failed task markers')
                write(record, state)
                return
            break
        time.sleep(30)
    verify_campaign(ROOT)
    rows = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    for extra_index, cpu in enumerate(CPUS[args.host]):
        index = OFFSETS[args.host] + extra_index
        child_record = ROOT / f'services/released_cpu.{args.host}.{index}.json'
        if child_record.exists():
            # A partial handoff is resumed without duplicating an issued launch.
            rows.append(json.loads(child_record.read_text()))
            continue
        with (ROOT / f'logs/worker.{args.host}.{index}.log').open('a') as log:
            proc = subprocess.Popen([settings['worker_python'], '-u',
                str(ROOT / 'services/released_cpu_worker.py'), '--host', args.host,
                '--extra-index', str(extra_index)], env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        row = dict(index=index, pid=proc.pid, cpu=cpu,
                   preferred_method='bolt' if index%2 == 0 else 'semanticopt', started=time.time())
        write(child_record, row)
        rows.append(row)
        time.sleep(.5)
    state.update(state='complete', finished=time.time(), workers=rows)
    write(record, state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
