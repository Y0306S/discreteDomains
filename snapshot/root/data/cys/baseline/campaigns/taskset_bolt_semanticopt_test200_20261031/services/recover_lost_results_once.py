"""Operator-only recovery explicitly authorized by the user on 2026-10-31.

Never invoked by workers or supervisors. Retains the unknown original outcome,
backs up each ledger, and releases exactly its saved pending proposal once.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from campaign_io import TaskStore, canonical, verify_campaign

TARGETS = {
    'bolt': ['losg_tasks_family_seed23', 'losg_tasks_family_seed96', 'losg_tasks_family_seed5'],
    'semanticopt': ['maf_family_seed22', 'char_rnn_language_model_family_seed71',
        'maf_family_seed88', 'char_rnn_language_model_family_seed20',
        'rnn_text_classification_family_seed63', 'rnn_text_classification_family_seed57',
        'maf_family_seed99', 'nvp_family_seed68'],
}
AUTHORIZATION = 'Rerun the saved configurations once, with an audit record'
RECOVERY_ID = 'user-authorized-lost-result-recovery-20261031'


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def recover(method, task, signature, execute):
    path = ROOT / 'results' / method / (task + '.sqlite')
    # An already released task may now be owned by a normal evaluator. Read its
    # durable authorization without taking away that worker's task lock.
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=30) as db:
        row = db.execute("SELECT value FROM state WHERE key='operator_recoveries'").fetchone()
    if row and any(x['id'] == RECOVERY_ID for x in json.loads(row[0])):
        return dict(method=method, task=task, action='already_released_once')
    store = TaskStore(path, dict(campaign=signature, task_id=task, method=method, seed=1))
    try:
        history = store.get('operator_recoveries', [])
        if any(x['id'] == RECOVERY_ID for x in history):
            return dict(method=method, task=task, action='already_released_once')
        paused, started, result, pending = [store.get(k) for k in
            ('paused', 'evaluation_started', 'evaluation_result', 'pending')]
        assert paused and started and pending and not store.get('completion'), task
        assert result['status'] == 'infrastructure_error', task
        assert result['returncode'] == 1, task
        assert 'Out of range float values are not JSON compliant' in result['supervisor_log_tail'], task
        assert store.get('active_scratch') is None, task
        rows = store.rows()
        attempt = len(rows) + 1
        assert started['attempt'] == attempt, task
        evidence = ROOT / 'evidence' / RECOVERY_ID
        backup = evidence / (method + '.' + task + '.sqlite')
        event = dict(id=RECOVERY_ID, at=time.time(), method=method, task=task,
            authorization=AUTHORIZATION, manual_protocol_exception=True,
            attempt=attempt, original_outcome='unknown; measured result lost during serialization',
            replacement='one new stochastic evaluation of the exact saved pending configuration',
            backup=str(backup), committed_prefix_sha256=digest(rows),
            pending_sha256=digest(pending), configuration=pending['proposal']['config'],
            original_evaluation_started=started, original_error=result, original_pause=paused,
            original_snapshot_sha256=digest(store.get('snapshot')),
            new_inference_requested=False)
        if execute:
            evidence.mkdir(parents=True, exist_ok=True)
            assert not backup.exists(), 'Backup already exists; inspect before resuming'
            with sqlite3.connect(backup) as db:
                store.db.backup(db)
            event_path = evidence / (method + '.' + task + '.json')
            event_path.write_text(json.dumps(event, indent=2) + '\n')
            # The event and release flags become visible in one durable transaction.
            with store.db:
                store.db.execute('INSERT OR REPLACE INTO state VALUES (?,?)',
                    ('operator_recoveries', canonical(history + [event])))
                for key in ('evaluation_started', 'evaluation_result', 'paused'):
                    store.db.execute('DELETE FROM state WHERE key=?', (key,))
            assert digest(store.rows()) == event['committed_prefix_sha256']
            assert digest(store.get('pending')) == event['pending_sha256']
            assert digest(store.get('snapshot')) == event['original_snapshot_sha256']
        return dict(method=method, task=task, attempt=attempt,
                    action='released_once' if execute else 'validated', backup=str(backup))
    finally:
        store.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    signature = verify_campaign(ROOT)
    output = [recover(method, task, signature, args.execute)
              for method, tasks in TARGETS.items() for task in tasks]
    print(json.dumps(dict(at=time.time(), signature=signature, tasks=output), indent=2))
