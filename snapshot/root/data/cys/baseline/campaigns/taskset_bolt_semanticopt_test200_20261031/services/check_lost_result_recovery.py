"""Read-only validation of the eleven explicitly authorized replacement draws."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from campaign_io import canonical, verify_campaign

DIRECTORY = ROOT / 'evidence/user-authorized-lost-result-recovery-20261031'


def snapshot():
    output = []
    paths = sorted(DIRECTORY.glob('bolt.*.json')) + sorted(DIRECTORY.glob('semanticopt.*.json'))
    assert len(paths) == 11
    for path in paths:
        event = json.loads(path.read_text())
        database = ROOT / 'results' / event['method'] / (event['task'] + '.sqlite')
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True, timeout=30) as db:
            db.execute('BEGIN')
            state = {k: json.loads(v) for k, v in db.execute('SELECT key,value FROM state')}
            rows = [json.loads(x[0]) for x in db.execute('SELECT payload FROM rounds ORDER BY attempt')]
        attempt = event['attempt']
        prefix_sha = hashlib.sha256(canonical(rows[:attempt - 1]).encode()).hexdigest()
        assert prefix_sha == event['committed_prefix_sha256'], str(database)
        assert len([e for e in state['operator_recoveries'] if e['id'] == event['id']]) == 1
        row = rows[attempt - 1] if len(rows) >= attempt else None
        if row:
            assert row['attempt'] == attempt and row['config'] == event['configuration']
            assert row['status'] in ('success', 'failure', 'timeout')
        else:
            assert state['pending']['proposal']['config'] == event['configuration']
        output.append(dict(method=event['method'], task=event['task'],
            replacement_attempt=attempt, committed_attempts=len(rows),
            replacement_committed=bool(row), replacement_status=row['status'] if row else None,
            original_outcome_unknown=True, evaluation_started=bool(state.get('evaluation_started')),
            paused=state.get('paused'), prefix_unchanged=True))
    report = dict(at=time.time(), signature=verify_campaign(ROOT), tasks=output,
        replacements_committed=sum(x['replacement_committed'] for x in output),
        paused=sum(bool(x['paused']) for x in output))
    target = DIRECTORY / 'validation_latest.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(target)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-seconds', type=int, default=0)
    args = parser.parse_args()
    deadline = time.monotonic() + min(max(args.wait_seconds, 0), 2400)
    while True:
        report = snapshot()
        print(json.dumps(report), flush=True)
        if report['replacements_committed'] == 11 or report['paused'] or time.monotonic() >= deadline:
            break
        time.sleep(min(20, max(0, deadline - time.monotonic())))
