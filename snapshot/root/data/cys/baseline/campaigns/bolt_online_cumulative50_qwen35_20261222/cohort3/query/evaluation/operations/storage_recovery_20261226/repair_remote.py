"""Move only query spill files to host-local tmpfs; preserve all database data."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import runtime
import psycopg
from psycopg import sql


def repair(host, slot):
    spec = dict(slot)
    name = 'bolt_local_tmp_20261226'
    target = Path('/dev/shm/bolt_local_spill_20261226') / f"port_{slot['db_port']}"
    before = {}
    with runtime.lock(Path(slot['pgdata']) / '.bolt_cpu_use.lock'):
        target.mkdir(parents=True, exist_ok=True)
        os.chown(target.parent, 10000, 10000)
        os.chown(target, 10000, 10000)
        target.chmod(0o700)
        with psycopg.connect(host='127.0.0.1', port=slot['db_port'], dbname='imdb',
                user='imdb', password='imdb', autocommit=True, connect_timeout=15) as conn:
            clients = conn.execute("SELECT pid,state FROM pg_stat_activity WHERE "
                "backend_type='client backend' AND pid<>pg_backend_pid()").fetchall()
            assert not clients, ('Database in use', clients)
            before = dict(conn.execute("SELECT name,setting FROM pg_settings WHERE name IN "
                "('temp_tablespaces','temp_file_limit','work_mem')").fetchall())
            # Administration connection only; evaluation connections retain the
            # database's existing read-only default.
            conn.execute('SET default_transaction_read_only = off')
            existing = conn.execute('SELECT pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname=%s', (name,)).fetchone()
            if existing:
                assert existing[0] == str(target)
            else:
                conn.execute(sql.SQL('CREATE TABLESPACE {} LOCATION {}').format(sql.Identifier(name), sql.Literal(str(target))))
            conn.execute(sql.SQL('ALTER DATABASE imdb SET temp_tablespaces = {}').format(sql.Identifier(name)))
        spec.update(temp_tablespace_name=name, local_temp_tablespace_dir=str(target))
        health = runtime.pgcheck(spec)
        with psycopg.connect(host='127.0.0.1', port=slot['db_port'], dbname='imdb',
                user='imdb', password='imdb', autocommit=True, connect_timeout=15) as conn:
            conn.execute("SET work_mem = '64kB'")
            conn.execute("SET statement_timeout = '60s'")
            explain = conn.execute('EXPLAIN (ANALYZE, FORMAT JSON) SELECT md5(i::text) '
                'FROM generate_series(1,100000) i ORDER BY 1').fetchone()[0]
            def sorts(node):
                found = [node] if node.get('Node Type') == 'Sort' else []
                return found + [item for child in node.get('Plans', []) for item in sorts(child)]
            assert any(node.get('Sort Space Type') == 'Disk' for node in sorts(explain[0]['Plan'])), explain
        report = dict(host=host, slot=slot['slot'], port=slot['db_port'], before=before,
            spec=spec, health=health, spill_test=explain, local_filesystem='tmpfs', at=time.time())
        runtime.atomic(ROOT / 'operations/storage_recovery_20261226' / f"{host}.w{slot['slot']:02}.json", report)
        runtime.atomic(ROOT / 'infrastructure' / f"{host}.w{slot['slot']:02}.json", health)
        return dict(slot=slot['slot'], port=slot['db_port'], healthy=True, spill_test='passed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True, choices=['LLMOptimizer4', 'LLMOptimizer5'])
    args = parser.parse_args()
    allocation = runtime.read(ROOT / 'allocation.json')
    slots = allocation['hosts'][args.host]['slots'][:7]
    free = shutil.disk_usage('/dev/shm').free
    # Each lane retains the original 2-GiB per-process spill cap. Require
    # baseline tmpfs headroom in addition to the seven leader-process budgets.
    assert free > (2 * len(slots) + 12) * 2**30, ('Insufficient spill headroom', free)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(lambda slot: repair(args.host, slot), slots))
    runtime.atomic(ROOT / 'operations/storage_recovery_20261226' / f'{args.host}.ready.json',
        dict(host=args.host, slots=reports, at=time.time(), initial_tmpfs_free=free))
    print(json.dumps(reports), flush=True)


if __name__ == '__main__':
    main()
