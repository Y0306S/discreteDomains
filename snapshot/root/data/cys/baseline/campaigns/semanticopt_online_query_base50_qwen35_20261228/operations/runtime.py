"""Finite, task-isolated SemanticOpt queues using existing PostgreSQL lanes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from common import atomic, canonical, digest, load, lock, verify

PY = '/root/data/cys/envs/bolt_clean_venv/bin/python'
INFER = '/root/data/cys/baseline/envs/taskset_qwen35_fast_20261030/bin/python'
PG_RUNTIME = ROOT.parent / 'bolt_online_cumulative50_qwen35_20261222/cohort4/query/evaluation/runtime.py'


def ticks(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except OSError:
        return None


def alive(record):
    return bool(record and ticks(record['pid']) == record['start_ticks'])


def environment(gpu=''):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        PYTHONHASHSEED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1',
        LD_LIBRARY_PATH='/root/data/cys/envs/pg16/lib')


def start(label, command):
    path = ROOT / 'processes' / (label + '.json')
    if path.exists() and alive(load(path)):
        return load(path)
    with (ROOT / 'logs' / (label + '.log')).open('ab', buffering=0) as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, env=environment(), start_new_session=True)
    record = dict(pid=process.pid, start_ticks=ticks(process.pid), command=command,
                  hostname=socket.gethostname(), at=time.time())
    atomic(path, record)
    return record


def health(port):
    from qwen_inference_transport import http_json
    try:
        return http_json(f'http://127.0.0.1:{port}/health', timeout=3)
    except Exception:
        return dict(ready=False)


def service_states():
    with ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(health, range(29300, 29312)))


def services():
    verify()
    records = []
    for i in range(12):
        config = ROOT / f'query/services/replica{i:02}.json'
        records.append(start(f'replica{i:02}', [INFER, '-u', str(ROOT/'services/qwen_inference_server.py'),
                                               'replica', '--config', str(config)]))
    atomic(ROOT / 'operations/service_launch.json', dict(replicas=records, at=time.time()))
    print(json.dumps(dict(launched=12, replicas=records)), flush=True)


def broker():
    states = service_states()
    assert len(states) == 12 and all(s.get('ready') for s in states), 'All 12 replicas must be ready'
    return start('broker', [INFER, '-u', str(ROOT/'services/qwen_inference_server.py'),
        'broker', '--config', str(ROOT/'query/services/broker.json')])


def pgcheck(spec):
    module_spec = importlib.util.spec_from_file_location('retained_pg_runtime', PG_RUNTIME)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    # A pressure guard may send new sessions to this database's existing disk
    # tablespace. Accept only the two explicitly owned, location-verified paths.
    import psycopg
    with psycopg.connect(host='127.0.0.1', port=spec['db_port'], dbname='imdb',
                          user='imdb', password='imdb', connect_timeout=15) as conn:
        current = conn.execute('SHOW temp_tablespaces').fetchone()[0]
        allowed = {spec['temp_tablespace_name']: spec['local_temp_tablespace_dir'],
                   'bolt_disk_tmp': spec['disk_temp_tablespace_dir']}
        assert current in allowed, ('Unexpected temporary tablespace', current)
        location = conn.execute('SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname=%s',
                                (current,)).fetchone()
        assert location and location[0] == allowed[current]
    checked = module.pgcheck(dict(spec, temp_tablespace_name=current))
    checked['allocation_spec'] = spec
    checked['spill_guard_mode'] = 'disk' if current == 'bolt_disk_tmp' else 'memory'
    return checked


def database_lease(path):
    """Wait for an owned lane to finish; contention is not a task failure."""
    while not (ROOT / 'STOP').exists():
        try:
            return lock(path)
        except BlockingIOError:
            time.sleep(2)
    return None


def run_task(args):
    recipe = verify()
    spec = load(ROOT/'allocation.json')['hosts'][args.host]['slots'][args.slot]
    folder = ROOT / 'query/runs' / args.task
    assert args.task in recipe['query']['test']
    os.environ.update(environment())
    os.sched_setaffinity(0, {spec['optimizer_cpu']})
    # Reuse the same database lease as all predecessor BOLT cohorts.
    lease = database_lease(Path(spec['pgdata'])/'.bolt_cpu_use.lock')
    if lease is None:
        return
    with lease:
        checked = pgcheck(spec)
        atomic(ROOT/'infrastructure'/f'{args.host}.slot{args.slot:02}.json', checked)
        atomic(folder/'execution.json', dict(task=args.task, host=args.host, spec=spec,
            hostname=socket.gethostname(), pid=os.getpid(), start_ticks=ticks(os.getpid()),
            recipe_sha256=digest(ROOT/'recipe.json'), at=time.time()))
        from evaluate import run
        os.environ['SEMANTICOPT_YIELD_FILE'] = str(ROOT/'STOP')
        signal.signal(signal.SIGTERM, lambda *_: (ROOT/'STOP').touch())
        run('query', args.task, spec['db_port'])


def completed(task):
    path = ROOT/'query/runs'/task/'status.json'
    return path.exists() and load(path).get('status') == 'complete'


def host(args):
    recipe = verify()
    specs = load(ROOT/'allocation.json')['hosts'][args.host]['slots']
    live = {}
    halted = [False]
    signal.signal(signal.SIGTERM, lambda *_: halted.__setitem__(0, True))
    with lock(ROOT/'locks'/(args.host+'.host.lock')):
        while True:
            for slot, item in list(live.items()):
                code = item['process'].poll()
                if code is None:
                    continue
                if not completed(item['task']) and not (ROOT/'STOP').exists():
                    atomic(ROOT/'query/runs'/item['task']/'failure.json', dict(task=item['task'],
                        exit_code=code, host=args.host, slot=slot, manual_review_required=True,
                        log=str(ROOT/'logs'/(item['task']+'.log')), at=time.time()))
                item['lease'].close()
                del live[slot]
            pending = [t for t in recipe['query']['test'] if not completed(t)
                       and not (ROOT/'query/runs'/t/'failure.json').exists()]
            stop = halted[0] or (ROOT/'STOP').exists()
            if not stop:
                for spec in specs:
                    slot = spec['slot']
                    if slot in live:
                        continue
                    fs = os.statvfs('/dev/shm')
                    if fs.f_bavail * fs.f_frsize < 12 * 2**30:
                        break
                    for task in pending:
                        try:
                            lease = lock(ROOT/'locks'/(task+'.claim'))
                        except BlockingIOError:
                            continue
                        if completed(task) or (ROOT/'query/runs'/task/'failure.json').exists():
                            lease.close()
                            continue
                        command = [PY, '-u', __file__, 'task', '--host', args.host,
                                   '--slot', str(slot), '--task', task]
                        with (ROOT/'logs'/(task+'.log')).open('ab', buffering=0) as log:
                            child = subprocess.Popen(command, env=environment(), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
                        live[slot] = dict(process=child, lease=lease, task=task)
                        pending.remove(task)
                        break
            atomic(ROOT/'operations'/(args.host+'.status.json'), dict(host=args.host,
                pid=os.getpid(), start_ticks=ticks(os.getpid()), at=time.time(),
                live=[dict(slot=s, task=v['task'], pid=v['process'].pid,
                           start_ticks=ticks(v['process'].pid)) for s, v in live.items()],
                completed=sum(completed(t) for t in recipe['query']['test']),
                stop_requested=stop))
            if not live and (stop or not pending):
                return
            time.sleep(5)


def start_hosts():
    assert health(29290).get('healthy_replicas') == 12
    for host_name in ['LLMOptimizer4', 'LLMOptimizer5']:
        # Loopback-only reverse forwarding lets remote workers use this GPU pool.
        start(host_name+'.tunnel', ['ssh','-N','-T','-o','BatchMode=yes',
            '-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes',
            '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
            '-R','127.0.0.1:29290:127.0.0.1:29290',host_name])
        probe = ('import json,urllib.request; '
                 'op=urllib.request.build_opener(urllib.request.ProxyHandler({})); '
                 'd=json.load(op.open("http://127.0.0.1:29290/health",timeout=15)); '
                 'assert d["healthy_replicas"]==12; print("GPU pool reachable")')
        for attempt in range(5):
            result = subprocess.run(['ssh',host_name,shlex.join([PY,'-c',probe])],
                                    capture_output=True,text=True,timeout=30)
            if result.returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError('Remote inference tunnel is not ready: '+host_name)
        command = [PY, '-u', __file__, 'host', '--host', host_name]
        start(host_name+'.host', ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',
            '-o','ServerAliveInterval=20',host_name, shlex.join(command)])


def progress():
    recipe = load(ROOT/'recipe.json')
    rows = []
    for task in recipe['query']['test']:
        f = ROOT/'query/runs'/task/'status.json'
        rows.append(load(f) if f.exists() else dict(task=task, evaluations=0, status='queued'))
    done = sum(r.get('status') == 'complete' for r in rows)
    fresh = sum(r.get('evaluations', 0) for r in rows)
    failures = [t for t in recipe['query']['test'] if (ROOT/'query/runs'/t/'failure.json').exists()]
    value = dict(status='complete' if done == 50 else 'running', at=time.time(),
        completed_tasks=done, total_tasks=50, fresh_evaluations=fresh, fresh_target=37500,
        cached_initial_observations=2500, failures=failures, tasks=rows)
    atomic(ROOT/'status.json', value)
    print(json.dumps({k:v for k,v in value.items() if k != 'tasks'}), flush=True)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['services','broker','start-hosts','host','task','status'])
    parser.add_argument('--host')
    parser.add_argument('--slot', type=int)
    parser.add_argument('--task')
    args = parser.parse_args()
    if args.role == 'services': services()
    elif args.role == 'broker': print(json.dumps(broker()))
    elif args.role == 'start-hosts': start_hosts()
    elif args.role == 'host': host(args)
    elif args.role == 'task': run_task(args)
    else: progress()


if __name__ == '__main__':
    main()
