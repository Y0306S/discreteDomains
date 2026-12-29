"""Add existing database lanes without restarting the original seven per host."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import time

import runtime as rt

ROOT = rt.ROOT
PLAN = ROOT / 'operations/extra_allocation.json'
PIN = ROOT / 'operations/expansion_identity.json'


def verify():
    recipe = rt.verify()
    for path, expected in rt.load(PIN)['files'].items():
        if rt.digest(path) != expected:
            raise ValueError('Expansion input changed: ' + path)
    return recipe


def capacity():
    fs = os.statvfs('/dev/shm')
    memory = Path('/sys/fs/cgroup/memory.max').read_text().strip()
    used = int(Path('/sys/fs/cgroup/memory.current').read_text())
    return dict(shm_free_gib=fs.f_bavail * fs.f_frsize / 2**30,
                memory_headroom_gib=(int(memory) - used) / 2**30 if memory != 'max' else 1e9)


def preflight(args):
    verify()
    import psycopg
    from psycopg import sql
    records = []
    for spec in rt.load(PLAN)['hosts'][args.host]['slots']:
        with rt.lock(Path(spec['pgdata']) / '.bolt_cpu_use.lock'):
            assert capacity()['shm_free_gib'] > 22
            assert capacity()['memory_headroom_gib'] > 34
            with psycopg.connect(host='127.0.0.1', port=spec['db_port'], dbname='imdb',
                                  user='imdb', password='imdb', connect_timeout=15,
                                  autocommit=True) as conn:
                with conn.cursor() as q:
                    q.execute("select pid from pg_stat_activity where backend_type='client backend' and pid<>pg_backend_pid()")
                    assert not q.fetchall(), 'Database already in use'
                    q.execute('SHOW data_directory')
                    assert q.fetchone()[0] == spec['pgdata']
                    # Enable maintenance writes only in this idle provisioning
                    # session. Query evaluation retains its read-only default.
                    q.execute('SET default_transaction_read_only = off')
                    # Match the existing seven lanes: local tmpfs spill rather
                    # than slow shared storage. This copies no database data.
                    path = Path(spec['local_temp_tablespace_dir'])
                    path.mkdir(parents=True, exist_ok=True)
                    os.chown(path, 10000, 10000)
                    path.chmod(0o700)
                    name = spec['temp_tablespace_name']
                    q.execute('select pg_tablespace_location(oid) from pg_tablespace where spcname=%s', (name,))
                    found = q.fetchone()
                    if found:
                        assert found[0] == str(path)
                    else:
                        q.execute(sql.SQL('CREATE TABLESPACE {} LOCATION {}').format(
                            sql.Identifier(name), sql.Literal(str(path))))
                    q.execute(sql.SQL('ALTER SYSTEM SET temp_tablespaces = {}').format(sql.Literal(name)))
                    q.execute(sql.SQL('ALTER DATABASE imdb SET temp_tablespaces = {}').format(sql.Literal(name)))
                    q.execute('SELECT pg_reload_conf()')
            time.sleep(1)
            record = rt.pgcheck(spec)
            assert record['settings']['temp_file_limit'] == '2GB'
            rt.atomic(ROOT / 'infrastructure' / f'{args.host}.slot{spec["slot"]:02}.json', record)
            records.append(record)
            print(json.dumps(dict(host=args.host, slot=spec['slot'], ready=True)), flush=True)
    rt.atomic(ROOT / 'operations' / f'{args.host}.extra_preflight.json',
              dict(host=args.host, databases=records, capacity=capacity(), at=time.time()))


def task(args):
    verify()
    specs = rt.load(PLAN)['hosts'][args.host]['slots']
    spec = next(s for s in specs if s['slot'] == args.slot)
    folder = ROOT / 'query/runs' / args.task
    assert args.task in rt.load(ROOT / 'recipe.json')['query']['test']
    os.environ.update(rt.environment())
    os.sched_setaffinity(0, {spec['optimizer_cpu']})
    lease = rt.database_lease(Path(spec['pgdata']) / '.bolt_cpu_use.lock')
    if lease is None:
        return
    with lease:
        checked = rt.pgcheck(spec)
        rt.atomic(ROOT / 'infrastructure' / f'{args.host}.slot{args.slot:02}.json', checked)
        rt.atomic(folder / 'execution.json', dict(task=args.task, host=args.host, spec=spec,
            hostname=socket.gethostname(), pid=os.getpid(), start_ticks=rt.ticks(os.getpid()),
            recipe_sha256=rt.digest(ROOT / 'recipe.json'), expansion_identity_sha256=rt.digest(PIN),
            at=time.time()))
        from evaluate import run
        os.environ['SEMANTICOPT_YIELD_FILE'] = str(ROOT / 'STOP')
        # A supervisor stop drains children instead of signalling active SQL.
        signal.signal(signal.SIGTERM, lambda *_: (ROOT / 'STOP').touch())
        run('query', args.task, spec['db_port'])


def host(args):
    recipe = verify()
    config = rt.load(PLAN)['hosts'][args.host]
    specs = config['slots']
    live = {}
    halted = [False]
    signal.signal(signal.SIGTERM, lambda *_: halted.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: halted.__setitem__(0, True))
    with rt.lock(ROOT / 'locks' / (args.host + '.extra.host.lock')):
        while True:
            for slot, item in list(live.items()):
                code = item['process'].poll()
                if code is None:
                    continue
                if not rt.completed(item['task']) and not (ROOT / 'STOP').exists():
                    rt.atomic(ROOT / 'query/runs' / item['task'] / 'failure.json',
                        dict(task=item['task'], exit_code=code, host=args.host, slot=slot,
                             manual_review_required=True, at=time.time()))
                item['lease'].close()
                del live[slot]
            pending = [t for t in recipe['query']['test'] if not rt.completed(t)
                       and not (ROOT / 'query/runs' / t / 'failure.json').exists()]
            stop = halted[0] or (ROOT / 'STOP').exists()
            if not stop:
                for spec in specs:
                    slot = spec['slot']
                    if slot in live:
                        continue
                    headroom = capacity()
                    # Reserve space for extra active lanes as well as keeping
                    # the original 12 GiB minimum. This is an admission guard,
                    # not a promise of aggregate PostgreSQL spill bounds.
                    if (headroom['shm_free_gib'] < config['min_shm_reserve_gib'] + 2 * (len(live) + 1)
                            or headroom['memory_headroom_gib'] < config['min_memory_reserve_gib']):
                        break
                    try:
                        probe = rt.lock(Path(spec['pgdata']) / '.bolt_cpu_use.lock')
                    except BlockingIOError:
                        continue
                    probe.close()
                    for name in pending:
                        try:
                            lease = rt.lock(ROOT / 'locks' / (name + '.claim'))
                        except BlockingIOError:
                            continue
                        if rt.completed(name) or (ROOT / 'query/runs' / name / 'failure.json').exists():
                            lease.close()
                            continue
                        command = [rt.PY, '-u', __file__, 'task', '--host', args.host,
                                   '--slot', str(slot), '--task', name]
                        try:
                            with (ROOT / 'logs' / (name + '.log')).open('ab', buffering=0) as log:
                                child = subprocess.Popen(command, env=rt.environment(), stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
                        except BaseException:
                            lease.close()
                            raise
                        live[slot] = dict(process=child, lease=lease, task=name)
                        pending.remove(name)
                        break
            rt.atomic(ROOT / 'operations' / (args.host + '.extra.status.json'),
                dict(host=args.host, pid=os.getpid(), start_ticks=rt.ticks(os.getpid()),
                     at=time.time(), stop_requested=stop, capacity=capacity(),
                     live=[dict(slot=s, task=v['task'], pid=v['process'].pid,
                                start_ticks=rt.ticks(v['process'].pid)) for s, v in live.items()]))
            if not live and (stop or not pending):
                return
            time.sleep(5)


def start():
    verify()
    assert rt.health(29290).get('healthy_replicas') == 12
    for name in rt.load(PLAN)['hosts']:
        preflight = rt.load(ROOT / 'operations' / (name + '.extra_preflight.json'))
        assert len(preflight['databases']) == 5
        command = [rt.PY, '-u', __file__, 'host', '--host', name]
        receipt = rt.start(name + '.extra.host', ['ssh', '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=20', name, shlex.join(command)])
        print(json.dumps(dict(host=name, supervisor=receipt)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['preflight', 'host', 'task', 'start'])
    parser.add_argument('--host', choices=['LLMOptimizer4', 'LLMOptimizer5'])
    parser.add_argument('--slot', type=int)
    parser.add_argument('--task')
    args = parser.parse_args()
    globals()[args.role](args) if args.role != 'start' else start()
