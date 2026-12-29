"""Bounded per-host takeover as individual ORPO+FSBO workers finish."""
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


def plan_releases(host, settings, source, issued):
    """Credit one terminal source worker per new coordinator; never use an active affinity."""
    prefix = 'machine2' if host == 'LLMOptimizer2' else 'machine4'
    pool = json.loads((source / f'workers/{prefix}.pool.json').read_text())
    config = json.loads((source / f'workers.{prefix}.json').read_text())
    if pool.get('state') in ('failed', 'blocked') or list((source / 'dispatch').glob('*.failed.json')):
        raise RuntimeError('Source has failed tasks; inspect saved evidence before releasing more workers')
    if pool.get('state') not in ('running', 'finished'):
        raise RuntimeError('Source pool is not in a recognized running/finished state')
    base = settings['cpu_pools'][host]
    primary = set(base['cpus'][:base['max_new_workers']])
    configured = {cpu for worker in config['workers'] for cpu in worker['cpus']}
    finished = {}
    for index, worker in enumerate(config['workers']):
        name = f'{prefix}-{index:02d}'
        path = source / f'workers/{name}.json'
        try:
            record = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if (record.get('state') != 'finished' or record.get('worker') != name
                or record.get('cpus') != worker['cpus']
                or path.stat().st_mtime < pool.get('started', 0)):
            continue
        events = record.get('events', [])
        if any(e.get('returncode') != 0 or e.get('evaluated') != config['trials'] for e in events):
            raise RuntimeError('Finished source worker has unsuccessful task evidence: ' + name)
        finished[name] = record
    if issued and any('source_worker' not in row for row in issued):
        raise RuntimeError('Legacy issued workers require explicit donor mapping before incremental takeover')
    used_donors = {row['source_worker'] for row in issued}
    used_cpus = {row['cpu'] for row in issued}
    used_indices = {row['index'] for row in issued}
    launches = []
    for extra_index, preferred_cpu in enumerate(CPUS[host]):
        index = OFFSETS[host] + extra_index
        if index in used_indices:
            continue
        candidates = [name for name in finished if name not in used_donors]
        candidates.sort(key=lambda name: preferred_cpu not in finished[name]['cpus'])
        for name in candidates:
            donor = finished[name]
            if preferred_cpu not in configured:
                cpu = preferred_cpu
            elif preferred_cpu in donor['cpus']:
                cpu = preferred_cpu
            else:
                available = [cpu for cpu in donor['cpus'] if cpu >= min(CPUS[host])]
                if not available:
                    continue
                cpu = available[0]
            if cpu in primary or cpu in used_cpus:
                continue
            launches.append(dict(index=index, extra_index=extra_index, cpu=cpu,
                source_worker=name, source_cpus=donor['cpus'],
                source_record=str(source / f'workers/{name}.json')))
            used_donors.add(name)
            used_cpus.add(cpu)
            break
    return dict(source_pool_state=pool['state'], source_finished=len(finished),
                source_total=len(config['workers']), launches=launches)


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
    if quota != 'max' and int(quota) / int(period) != pool['quota']:
        raise RuntimeError('CPU quota changed; allocation requires review')
    issued = [json.loads(p.read_text()) for p in sorted(
        (ROOT / 'services').glob(f'released_cpu.{args.host}.*.json'))]
    plan = dict(host=args.host, additional_workers=len(CPUS[args.host]),
        existing_workers=pool['max_new_workers'], cpus=CPUS[args.host],
        total_workers=pool['max_new_workers'] + len(CPUS[args.host]),
        trigger='each individual source worker finishes successfully',
        poll_seconds=10, quota=pool['quota'], reserve=pool['reserve_cores'])
    if args.plan:
        print(json.dumps(dict(plan, **plan_releases(args.host, settings, SOURCE, issued))), flush=True)
        return
    lock = (ROOT / f'services/released_cpu_handoff.{args.host}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = ROOT / f'services/released_cpu_handoff.{args.host}.json'
    state = dict(plan, state='waiting', supervisor_pid=os.getpid(), started=time.time(), workers=issued)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    while len(issued) < len(CPUS[args.host]):
        try:
            observation = plan_releases(args.host, settings, SOURCE, issued)
        except RuntimeError as exc:
            state.update(state='blocked', reason=str(exc), checked_at=time.time())
            write(record, state)
            raise
        state.update({k: v for k, v in observation.items() if k != 'launches'})
        for release in observation['launches']:
            if release['cpu'] not in os.sched_getaffinity(0):
                raise RuntimeError('Released affinity is unavailable')
            verify_campaign(ROOT)
            index = release['index']
            child_record = ROOT / f'services/released_cpu.{args.host}.{index}.json'
            if child_record.exists():
                raise RuntimeError('Unexpected duplicate launch record: ' + str(child_record))
            with (ROOT / f'logs/worker.{args.host}.{index}.log').open('a') as log:
                proc = subprocess.Popen([settings['worker_python'], '-u',
                    str(ROOT / 'services/released_cpu_worker.py'), '--host', args.host,
                    '--extra-index', str(release['extra_index']), '--cpu', str(release['cpu'])],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            row = dict(release, pid=proc.pid, host=args.host,
                preferred_method='bolt' if index % 2 == 0 else 'semanticopt', started=time.time())
            write(child_record, row)
            issued.append(row)
            state.update(state='partial', checked_at=time.time(), workers=issued,
                         launched_workers=len(issued), current_total_workers=pool['max_new_workers'] + len(issued))
            write(record, state)
            print(json.dumps(dict(event='incremental_launch', **row)), flush=True)
            time.sleep(.5)
        state.update(state='partial' if issued else 'waiting', checked_at=time.time(),
                     workers=issued, launched_workers=len(issued),
                     current_total_workers=pool['max_new_workers'] + len(issued))
        write(record, state)
        if len(issued) < len(CPUS[args.host]):
            time.sleep(10)
    state.update(state='complete', finished=time.time(), actual_cpus=[row['cpu'] for row in issued])
    write(record, state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
