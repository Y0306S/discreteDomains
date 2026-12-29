"""Audit an explicit terminal temp-filesystem error; preserve its censored point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt


def candidates():
    if (HERE / 'standby.ready.json').exists():
        standby = rt.load(HERE / 'standby.ready.json')
        yield standby['host'], standby['spec']
    config = rt.load(ROOT / 'allocation.json')
    extra = rt.load(ROOT / 'operations/extra_allocation.json')
    for host in config['hosts']:
        for spec in config['hosts'][host]['slots'] + extra['hosts'][host]['slots']:
            yield host, spec


def audit(task):
    recipe = rt.verify()
    assert task in recipe['query']['test']
    directory = ROOT / 'query/runs' / task
    receipt = HERE / (task + '.audit.json')
    if receipt.exists():
        return rt.load(receipt)
    failure = rt.load(directory / 'failure.json')
    execution = rt.load(directory / 'execution.json')
    log = (ROOT / 'logs' / (task + '.log')).read_text()
    assert log.count('Traceback (most recent call last):') == 1
    error = log.rstrip().splitlines()[-1]
    match = re.fullmatch(r'psycopg.errors.DiskFull: (could not write to file "pg_tblspc/[0-9]+/PG_[0-9]+_[0-9]+/pgsql_tmp/[^"\n]+": No space left on device)', error)
    if not match:
        raise RuntimeError('Only the exact terminal PostgreSQL temp-file DiskFull error is recoverable here')
    message = match.group(1)
    original = directory / 'observations.sqlite'
    before = HERE / (task + '.before.sqlite')
    with sqlite3.connect(original, timeout=120) as db:
        with sqlite3.connect(before) as snapshot:
            db.backup(snapshot)
            assert snapshot.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        rows = db.execute('SELECT n,value FROM records ORDER BY n').fetchall()
        pending = json.loads(db.execute("SELECT value FROM state WHERE key='pending'").fetchone()[0])
        initial = json.loads(db.execute("SELECT value FROM state WHERE key='initial'").fetchone()[0])
        assert pending['status'] == 'in_flight'
        assert pending['number'] == len(rows) == 445
        assert rows[-1][0] == 444
        assert json.loads(rows[-1][1])['at'] <= pending['started_at'] <= failure['at']
        assert execution['host'] == failure['host']
        assert 'Unresolved oracle call' not in log
        penalty = min(max(r['objective'] for r in initial), recipe['query']['timeout_seconds'] * 2)
        event = dict(task=task, kind='audited_terminal_temp_storage_failure',
            sqlstate='53100', error=message, failure=failure, original_pending=pending,
            prior_records_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
            snapshot=str(before), recipe_sha256=rt.digest(ROOT / 'recipe.json'),
            result_is_censored_resource_penalty=True, successful_runtime_observed=False,
            statement_reexecuted=False, at=time.time())
        # This is the existing resource-error penalty, never a measured runtime
        # or successful result. The explicit server error proves SELECT failed.
        pending = dict(pending, status='measured', result=dict(
            configuration=pending['answer']['next_configuration'], objective=penalty,
            status='query_resource_error', censored=True, feasible=True,
            oracle=dict(runtime=penalty, censored=1, status='query_resource_error',
                sqlstate='53100', error=message, runtime_is_penalty=True,
                resource_limit='postgres_temporary_storage_exhausted',
                recovery_audit=str(receipt)),
            evaluation_provenance=dict(started_at=pending['started_at'],
                failure_detected_at=failure['at'], hostname=execution['hostname'],
                host=execution['host'], db_port=execution['spec']['db_port'],
                phase='semanticopt_online', model=recipe['query']['base'],
                terminal_failure_audited=True, recovery_audit=str(receipt))))
        with db:
            db.execute('INSERT INTO state VALUES (?,?)',
                ('audited_terminal_failure_445', rt.canonical(event)))
            db.execute("UPDATE state SET value=? WHERE key='pending'", (rt.canonical(pending),))
        rt.atomic(receipt, event)
    rt.atomic(HERE / (task + '.failure.original.json'), failure)
    (directory / 'failure.json').unlink()
    return event


def main(args):
    rt.verify()
    assert args.host in ['LLMOptimizer4', 'LLMOptimizer5']
    with rt.lock(ROOT / 'locks' / (args.task + '.claim')):
        event = audit(args.task)
        rt.atomic(HERE / (args.task + '.resume.status.json'),
            dict(status='waiting_for_database', task=args.task, host=args.host,
                pid=os.getpid(), start_ticks=rt.ticks(os.getpid()), at=time.time()))
        selected = None
        while selected is None:
            if (ROOT / 'STOP').exists():
                return
            for spec in [s for h,s in candidates() if h == args.host]:
                try:
                    lease = rt.lock(Path(spec['pgdata']) / '.bolt_cpu_use.lock')
                except BlockingIOError:
                    continue
                selected = spec
                break
            if selected is None:
                time.sleep(.5)
        with lease:
            checked = rt.pgcheck(selected)
            os.environ.update(rt.environment())
            os.sched_setaffinity(0, {selected['optimizer_cpu']})
            os.environ['SEMANTICOPT_YIELD_FILE'] = str(ROOT / 'STOP')
            path = ROOT / 'query/runs' / args.task
            rt.atomic(HERE / (args.task + '.execution.previous.json'), rt.load(path / 'execution.json'))
            rt.atomic(path / 'execution.json', dict(task=args.task, host=args.host, spec=selected,
                hostname=socket.gethostname(), pid=os.getpid(), start_ticks=rt.ticks(os.getpid()),
                recipe_sha256=rt.digest(ROOT / 'recipe.json'), recovery_audit=event['at'], at=time.time()))
            rt.atomic(HERE / (args.task + '.resume.status.json'),
                dict(status='running', task=args.task, host=args.host, spec=selected,
                    pid=os.getpid(), start_ticks=rt.ticks(os.getpid()), at=time.time()))
            from evaluate import run
            run('query', args.task, selected['db_port'])
            rt.atomic(HERE / (args.task + '.resume.status.json'),
                dict(status='complete' if rt.completed(args.task) else 'yielded', at=time.time()))
            if selected.get('temporary_storage') == 'persistent_disk' and rt.completed(args.task):
                import subprocess
                subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups',
                    '/root/data/cys/envs/pg16/bin/pg_ctl','-D',selected['pgdata'],
                    '-m','fast','-w','stop'],check=True,cwd='/tmp',env=rt.environment(),timeout=120)
                rt.atomic(HERE / 'standby.stopped.json',dict(task=args.task,at=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--task', required=True)
    main(parser.parse_args())
