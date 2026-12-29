"""Requeue only proven pre-SQL failures; archive every durable journal first."""
import argparse
import hashlib
import json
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


def audit(task, clear=True):
    assert task in rt.verify()['query']['test']
    folder = ROOT / 'query/runs' / task
    failure = rt.load(folder / 'failure.json')
    log = (ROOT / 'logs' / (task + '.log')).read_text()
    terminal = log.rstrip().splitlines()[-1]
    if terminal == ('qwen_inference_transport.SharedInferenceError: '
                    'Shared inference transport failed; evaluation not started'):
        kind = 'inference_transport_before_sql'
    elif (terminal == 'BlockingIOError: [Errno 11] Resource temporarily unavailable'
          and "with lock(Path(spec['pgdata'])/'.bolt_cpu_use.lock')" in log[-2000:]):
        kind = 'database_lease_before_sql'
    else:
        raise RuntimeError(f'Unrecognized terminal failure for {task}: {terminal}')
    destination = HERE / 'safe_requeues' / task
    destination.mkdir(parents=True, exist_ok=True)
    assert not (destination / 'audit.json').exists(), 'Already audited; inspect prior receipt'
    dbpath = folder / 'observations.sqlite'
    evidence = dict(task=task, kind=kind, failure=failure, terminal_error=terminal,
                    log_sha256=hashlib.sha256(log.encode()).hexdigest(),
                    sql_reexecuted=False, results_modified=False, at=time.time())
    (destination / 'failure.log').write_text(log)
    if dbpath.exists():
        with sqlite3.connect(f'file:{dbpath}?mode=ro', uri=True, timeout=120) as db:
            with sqlite3.connect(destination / 'before.sqlite') as snapshot:
                db.backup(snapshot)
                assert snapshot.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
            rows = db.execute('select n,value from records order by n').fetchall()
            state = dict(db.execute('select key,value from state'))
            pending = json.loads(state.get('pending', 'null'))
            assert pending is None or pending.get('status') in ('selected', 'measured'), pending
            if kind == 'inference_transport_before_sql':
                assert pending is None, 'Inference must precede pending SQL selection'
            evidence.update(records=len(rows), pending_status=pending.get('status') if pending else None,
                records_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                state_sha256=hashlib.sha256(json.dumps(sorted(state.items())).encode()).hexdigest())
    else:
        assert kind == 'database_lease_before_sql'
        evidence.update(records=0, pending_status=None, journal_existed=False)
    rt.atomic(destination / 'failure.original.json', failure)
    rt.atomic(destination / 'audit.json', evidence)
    if clear:
        (folder / 'failure.json').unlink()
    return evidence


def standby_task(task):
    """Use the verified spare CPU lane for one task, then shut down its PG."""
    rt.verify()
    owned = rt.load(HERE / 'standby.ready.json')
    spec = owned['spec']
    status = HERE / 'standby.task.status.json'
    with rt.lock(ROOT / 'locks' / (task + '.claim')):
        with rt.lock(Path(spec['pgdata']) / '.bolt_cpu_use.lock'):
            rt.pgcheck(spec)
            event = audit(task)
            os.environ.update(rt.environment())
            os.sched_setaffinity(0, {spec['optimizer_cpu']})
            os.environ['SEMANTICOPT_YIELD_FILE'] = str(ROOT / 'STOP')
            signal.signal(signal.SIGTERM, lambda *_: (ROOT / 'STOP').touch())
            folder = ROOT / 'query/runs' / task
            if (folder / 'execution.json').exists():
                rt.atomic(HERE / (task + '.execution.previous.json'), rt.load(folder / 'execution.json'))
            identity = dict(task=task, host=owned['host'], spec=spec,
                hostname=socket.gethostname(), pid=os.getpid(), start_ticks=rt.ticks(os.getpid()),
                recipe_sha256=rt.digest(ROOT / 'recipe.json'), recovery_audit=event['at'], at=time.time())
            rt.atomic(folder / 'execution.json', identity)
            rt.atomic(status, dict(identity, status='running'))
            try:
                from evaluate import run
                run('query', task, spec['db_port'])
                rt.atomic(status, dict(identity, status='complete' if rt.completed(task) else 'yielded', at=time.time()))
            except BaseException as exc:
                rt.atomic(folder / 'failure.json', dict(task=task, host=owned['host'], slot=12,
                    manual_review_required=True, exception_type=type(exc).__name__, at=time.time()))
                rt.atomic(status, dict(identity, status='failed', exception_type=type(exc).__name__, at=time.time()))
                raise
            finally:
                # run() has returned/unwound: no statement is still owned by this
                # worker. Stop only the identity-checked dedicated PostgreSQL.
                assert rt.ticks(owned['check']['pid']) == owned['check']['start_ticks']
                assert int(Path(spec['pgdata'], 'postmaster.pid').read_text().splitlines()[0]) == owned['check']['pid']
                subprocess.run(['setpriv', '--reuid=10000', '--regid=10000', '--clear-groups',
                    '/root/data/cys/envs/pg16/bin/pg_ctl', '-D', spec['pgdata'], '-m', 'fast', '-w', 'stop'],
                    check=True, cwd='/tmp', env=rt.environment(), timeout=60)
                rt.atomic(HERE / 'standby.stopped.json', dict(task=task, pgdata=spec['pgdata'], at=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--standby-task')
    args = parser.parse_args()
    if args.standby_task:
        standby_task(args.standby_task)
        return
    results = []
    for path in sorted((ROOT / 'query/runs').glob('*/failure.json')):
        task = path.parent.name
        try:
            with rt.lock(ROOT / 'locks' / (task + '.claim')):
                results.append(audit(task))
        except BlockingIOError:
            results.append(dict(task=task, status='claimed_elsewhere'))
    rt.atomic(HERE / 'safe_requeues.json', dict(tasks=results, at=time.time()))
    print(rt.canonical(dict(requeued=len(results), tasks=[r['task'] for r in results])))


if __name__ == '__main__':
    main()
