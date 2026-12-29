"""Finite metadata-only verification; never executes a workload query."""
import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt
import psycopg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True, choices=['LLMOptimizer4', 'LLMOptimizer5'])
    args = parser.parse_args()
    rt.verify()
    specs = rt.load(ROOT / 'allocation.json')['hosts'][args.host]['slots']
    specs += rt.load(ROOT / 'operations/extra_allocation.json')['hosts'][args.host]['slots']
    databases = []
    for spec in specs:
        with psycopg.connect(host='127.0.0.1', port=spec['db_port'], dbname='imdb',
                user='imdb', password='imdb', connect_timeout=10, autocommit=True) as db:
            data, temp, limit, parallel = db.execute(
                "SELECT current_setting('data_directory'), current_setting('temp_tablespaces'), "
                "current_setting('temp_file_limit'), current_setting('max_parallel_workers_per_gather')").fetchone()
            assert data == spec['pgdata']
            allowed = {spec['temp_tablespace_name']: spec['local_temp_tablespace_dir'],
                       'bolt_disk_tmp': spec['disk_temp_tablespace_dir']}
            assert temp in allowed
            for name, expected_location in allowed.items():
                location = db.execute('SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname=%s', (name,)).fetchone()
                assert location and location[0] == expected_location, (spec['db_port'], name)
            assert limit == '2GB' and parallel == '2'
            databases.append(dict(port=spec['db_port'], tablespace=temp, temp_file_limit=limit,
                                  max_parallel_workers_per_gather=parallel, verified=True))
    workers = []
    for suffix in ['.status.json', '.extra.status.json']:
        state = rt.load(ROOT / 'operations' / (args.host + suffix))
        assert time.time() - state['at'] < 20
        assert rt.alive(state)
        for record in state['live']:
            workers.append(dict(record, alive=rt.alive(record)))
    guard = rt.load(HERE / (args.host + '.spill_guard.status.json'))
    assert guard['error'] is None and time.time() - guard['at'] < 20 and rt.alive(guard)
    result = dict(host=args.host, at=time.time(), databases=databases, workers=workers,
                  spill_guard=guard, cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip())
    rt.atomic(HERE / (args.host + '.verification.json'), result)
    print(rt.canonical(dict(host=args.host, verified_databases=len(databases),
        scheduled_tasks=len(workers), live_tasks=sum(w['alive'] for w in workers), guard_healthy=True)))


if __name__ == '__main__':
    main()
