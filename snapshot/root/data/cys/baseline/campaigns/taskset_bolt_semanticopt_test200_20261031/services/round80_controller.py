"""Bounded live stopping control; workers honor durable user pauses at task boundaries.

Only control metadata is written. A currently owned evaluation can finish and
commit. Committed rows, pending proposals and optimizer state are never edited.
The original optimizer horizon stays 100; this is an early stopping instruction.
"""
import argparse
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from campaign_io import canonical, verify_campaign

LIMIT = 80
REASON = 'User requested remaining TaskSet tasks run until round 80 on 2026-11-01'


def enforce(path, execute=True):
    if not path.exists():
        return dict(rounds=0, reached=False, in_progress=False)
    connection = sqlite3.connect(path, timeout=2) if execute else sqlite3.connect(
        f'file:{path}?mode=ro', uri=True, timeout=2)
    try:
        connection.execute('BEGIN IMMEDIATE' if execute else 'BEGIN')
        try:
            count = connection.execute('SELECT count(*) FROM rounds').fetchone()[0]
            state = {k: json.loads(v) for k, v in connection.execute(
                "SELECT key,value FROM state WHERE key IN ('completion','paused','round_limit','evaluation_started','evaluation_result')")}
        except sqlite3.OperationalError as exc:
            if 'no such table' in str(exc):
                return dict(rounds=0, reached=False, in_progress=False)
            raise
        active = bool(state.get('evaluation_started') and not state.get('evaluation_result'))
        paused = state.get('paused')
        infrastructure_paused = bool(paused and paused.get('kind') != 'operator_round_limit')
        reached = count >= LIMIT
        if execute and reached and not state.get('completion'):
            if not state.get('round_limit'):
                event = dict(limit=LIMIT, reason=REASON, at=time.time(),
                    rounds_when_observed=count, status='stopped_at_user_limit',
                    allow_owned_attempt_to_finish=True, original_optimizer_horizon=100)
                connection.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('round_limit', canonical(event)))
            if not paused:
                connection.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('paused', canonical(dict(
                    kind='operator_round_limit', limit=LIMIT, at=time.time(),
                    error=REASON, worker='round80_controller'))))
        connection.commit()
        return dict(rounds=count, reached=reached, in_progress=active,
            complete_original_budget=bool(state.get('completion')),
            infrastructure_paused=infrastructure_paused,
            stop_marker=bool(state.get('round_limit')) or (execute and reached and not state.get('completion')))
    finally:
        connection.close()


def snapshot(root=ROOT, execute=True):
    tasks = json.loads((root / 'assets/test200.json').read_text())['test']
    result = dict(at=time.time(), round_limit=LIMIT, original_optimizer_horizon=100,
                  execute=execute, methods={})
    for method in ('bolt', 'semanticopt'):
        rows = []
        for task in tasks:
            try:
                rows.append(dict(task=task, **enforce(root / 'results' / method / (task + '.sqlite'), execute)))
            except sqlite3.OperationalError as exc:
                if 'locked' not in str(exc).lower():
                    raise
                rows.append(dict(task=task, reached=False, locked=True, rounds=0, in_progress=True))
        result['methods'][method] = dict(tasks=200,
            reached_round80=sum(x['reached'] for x in rows),
            remaining_tasks=sum(not x['reached'] for x in rows),
            remaining_evaluations=sum(max(0, LIMIT-x['rounds']) for x in rows),
            original_100_round_complete=sum(x.get('complete_original_budget', False) for x in rows),
            limit_markers=sum(x.get('stop_marker', False) for x in rows),
            active_evaluations=sum(x['in_progress'] for x in rows),
            infrastructure_paused=[x['task'] for x in rows if x.get('infrastructure_paused')],
            tasks_detail=rows)
    result['all_reached_limit'] = all(x['reached_round80']==200 for x in result['methods'].values())
    result['drained'] = all(x['active_evaluations']==0 for x in result['methods'].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    signature = verify_campaign(ROOT)
    lock = (ROOT / 'services/round80_controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = ROOT / 'evidence/round80_limit_20261101'
    directory.mkdir(exist_ok=True)
    while True:
        status = snapshot(execute=args.execute)
        status.update(campaign_identity=signature, controller_pid=__import__('os').getpid())
        target = ROOT / 'services/round80_status.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(status, indent=2)+'\n')
        temp.replace(target)
        print(json.dumps({**status, 'methods': {m:{k:v for k,v in s.items() if k!='tasks_detail'}
                                               for m,s in status['methods'].items()}}), flush=True)
        if not args.execute or (status['all_reached_limit'] and status['drained']):
            break
        time.sleep(2)


if __name__ == '__main__':
    main()
