#!/usr/bin/env python3
"""Read completed SemanticOPT journals; distinguish validity from objective quality.

No inference, SQL execution, writes to the campaign, or oracle replay occurs.
"""
import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def rejection_category(message):
    if message == 'Duplicate configuration':
        return 'duplicate_configuration'
    if message.startswith('Invalid canonical query configuration:'):
        return 'invalid_query_plan'
    return 'parse_or_response_schema_error'


def audit_task(root, task, expected):
    database = root/'query/runs'/task/'observations.sqlite'
    with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=30) as db:
        db.execute('BEGIN')
        rows = [json.loads(r[0]) for r in db.execute('SELECT value FROM records ORDER BY n')]
        if len(rows) != expected:
            raise ValueError(f'{task}: saved completion and journal count differ')
        initial = json.loads(db.execute("SELECT value FROM state WHERE key='initial'").fetchone()[0])
        builds = [json.loads(r[0]) for r in db.execute("SELECT value FROM state WHERE key LIKE 'batch_build_%' ORDER BY key")]
        requests = [json.loads(r[0]) for r in db.execute("SELECT value FROM state WHERE key LIKE 'batch_request_%' ORDER BY key")]
    errors = Counter()
    details = Counter()
    for build in builds:
        for error in build.get('errors', []):
            message = error['error']
            errors[rejection_category(message)] += 1
            details[message] += 1
    sources = Counter(r.get('proposal_source', 'unknown') for r in rows)
    outcomes = {}
    incumbent = min(r['objective'] for r in initial if r['status'] == 'success' and not r.get('censored'))
    initial_best = incumbent
    for row in rows:
        source = row.get('proposal_source', 'unknown')
        counts = outcomes.setdefault(source, dict(evaluations=0, uncensored=0, censored=0, incumbent_improvements=0))
        counts['evaluations'] += 1
        usable = (row['status'] == 'success' and not row.get('censored')
                  and row.get('feasible', True) and math.isfinite(row['objective']))
        counts['uncensored' if usable else 'censored'] += 1
        if usable and row['objective'] < incumbent:
            counts['incumbent_improvements'] += 1
            incumbent = row['objective']
    output_limit = sum(r.get('generation', {}).get('output_tokens') ==
                       r.get('settings', {}).get('max_new_tokens')
                       for r in requests if r.get('generation') and r.get('settings', {}).get('max_new_tokens'))
    return dict(task=task, evaluations=len(rows), sources=dict(sources),
                rejection_events=dict(errors), rejection_messages=dict(details),
                llm_requests=len(requests), requests_hitting_output_limit=output_limit,
                outcomes_by_source=outcomes, initial_best_seconds=initial_best,
                final_best_seconds=incumbent,
                journal_logical_sha256=hashlib.sha256(json.dumps(dict(initial=initial, rows=rows, builds=builds,
                    requests=requests), sort_keys=True, separators=(',', ':')).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = (args.campaign/'status.json').read_bytes()
    status = json.loads(raw)
    tasks = [audit_task(args.campaign, t['task'], t['evaluations'])
             for t in status['tasks'] if t.get('status') == 'complete']
    aggregate = {k:dict(sum((Counter(t[k]) for t in tasks), Counter()))
                 for k in ['sources', 'rejection_events', 'rejection_messages']}
    aggregate.update(completed_tasks=len(tasks), evaluations=sum(t['evaluations'] for t in tasks),
                     llm_requests=sum(t['llm_requests'] for t in tasks),
                     requests_hitting_output_limit=sum(t['requests_hitting_output_limit'] for t in tasks))
    aggregate['random_fallback_fraction'] = aggregate['sources'].get('random_fallback', 0)/aggregate['evaluations'] if tasks else None
    result = dict(captured_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), campaign=str(args.campaign),
                  status_at=status.get('at'), status_sha256=hashlib.sha256(raw).hexdigest(),
                  aggregate=aggregate, tasks=tasks,
                  interpretation='Rejection counts are validation/parse events, not oracle outcomes, with different denominators. '
                    'Output-limit hits do not by themselves prove truncation. Source outcome comparisons are descriptive, '
                    'not randomized: proposals occur at different stages with different incumbent values. '
                    'Only completed tasks are included; do not extrapolate to the full cohort.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps(aggregate, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
