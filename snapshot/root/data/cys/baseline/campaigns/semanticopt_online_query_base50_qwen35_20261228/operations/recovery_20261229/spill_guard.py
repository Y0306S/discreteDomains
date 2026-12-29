"""Finite pressure guard: new SQL spills to existing disk space under pressure."""
import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt


def mode_for(free_gib, previous):
    if free_gib < 22:
        return 'disk'
    if free_gib > 27:
        return 'memory'
    return previous


def free_gib(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def configure(specs, mode):
    import psycopg
    from psycopg import sql
    for spec in specs:
        name = 'bolt_disk_tmp' if mode == 'disk' else spec['temp_tablespace_name']
        location = spec['disk_temp_tablespace_dir'] if mode == 'disk' else spec['local_temp_tablespace_dir']
        with psycopg.connect(host='127.0.0.1', port=spec['db_port'], dbname='imdb',
                              user='imdb', password='imdb', connect_timeout=5,
                              autocommit=True) as conn:
            current = conn.execute('SHOW data_directory').fetchone()[0]
            assert current == spec['pgdata']
            observed = conn.execute('SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname=%s',
                                    (name,)).fetchone()
            assert observed and observed[0] == location
            if conn.execute('SHOW temp_tablespaces').fetchone()[0] == name:
                continue
            # ALTER DATABASE affects only newly opened sessions. Running SQL
            # keeps its current connection, statement timeout and result.
            conn.execute('SET default_transaction_read_only = off')
            conn.execute(sql.SQL('ALTER DATABASE imdb SET temp_tablespaces = {}').format(sql.Literal(name)))


def main(args):
    rt.verify()
    specs = rt.load(ROOT / 'allocation.json')['hosts'][args.host]['slots']
    specs += rt.load(ROOT / 'operations/extra_allocation.json')['hosts'][args.host]['slots']
    path = HERE / (args.host + '.spill_guard.status.json')
    mode = 'memory'
    with rt.lock(ROOT / 'locks' / (args.host + '.spill_guard.lock')):
        while True:
            if (ROOT / 'COMPLETE_AND_BACKED_UP.json').exists() or (ROOT / 'operations/gpu_release.json').exists():
                configure(specs, 'memory')
                rt.atomic(path, dict(status='complete', restored_mode='memory', at=time.time()))
                return
            if (HERE / 'STOP_SPILL_GUARDS').exists():
                rt.atomic(path, dict(status='stopped', mode=mode, at=time.time()))
                return
            shm = free_gib('/dev/shm')
            disk = free_gib('/root/data')
            target = mode_for(shm, mode)
            error = None
            try:
                if target == 'disk' and disk < 64:
                    raise RuntimeError('Disk reserve below 64 GiB; cannot admit overflow spill')
                if target != mode or not path.exists():
                    configure(specs, target)
                    with (HERE / (args.host + '.spill_transitions.jsonl')).open('a') as log:
                        log.write(rt.canonical(dict(previous=mode, mode=target, shm_free_gib=shm,
                                                   disk_free_gib=disk, at=time.time())) + '\n')
                    mode = target
            except Exception as exc:
                error = dict(type=type(exc).__name__, message=str(exc)[:400])
            rt.atomic(path, dict(status='running' if error is None else 'needs_review', host=args.host,
                pid=os.getpid(), start_ticks=rt.ticks(os.getpid()), mode=mode,
                shm_free_gib=shm, disk_free_gib=disk, error=error, at=time.time()))
            time.sleep(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=['LLMOptimizer4', 'LLMOptimizer5'], required=True)
    main(parser.parse_args())
