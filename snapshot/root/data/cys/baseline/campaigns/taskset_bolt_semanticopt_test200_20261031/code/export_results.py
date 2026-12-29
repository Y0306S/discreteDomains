#!/usr/bin/env python3
"""Export measured scores and monotonically improving incumbents for plotting."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ['task_id', 'method', 'evaluation', 'status', 'timeout', 'objective', 'perf',
               'normalized_score', 'best_objective', 'best_perf', 'best_normalized_score', 'elapsed_seconds', 'config',
               'trajectory_has_recovery', 'is_replacement_measurement', 'recovery_id']
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        paths = sorted((ROOT / 'results').glob('*.sqlite'))
        paths += sorted((ROOT / 'results').glob('bolt/*.sqlite'))
        paths += sorted((ROOT / 'results').glob('semanticopt/*.sqlite'))
        for path in paths:
            method = path.parent.name if path.parent.name in ('bolt', 'semanticopt') else 'semanticopt'
            with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
                db.execute('BEGIN')
                state = db.execute("SELECT value FROM state WHERE key='operator_recoveries'").fetchone()
                recoveries = json.loads(state[0]) if state else []
                replacements = {event['attempt']: event['id'] for event in recoveries}
                for (payload,) in db.execute('SELECT payload FROM rounds ORDER BY attempt'):
                    row = json.loads(payload)
                    evaluation, best = row['evaluation'], row['best_objective']
                    writer.writerow(dict(task_id=path.stem, method=method, evaluation=row['attempt'],
                        status=row['status'], timeout=row['timeout'], objective=evaluation.get('objective'),
                        perf=evaluation.get('perf'), normalized_score=evaluation.get('normalized_score'),
                        best_objective=best, best_perf=row['best_perf'],
                        best_normalized_score=1 - best if best is not None else None,
                        elapsed_seconds=evaluation.get('elapsed_seconds'), config=json.dumps(row['config'], sort_keys=True),
                        trajectory_has_recovery=bool(recoveries),
                        is_replacement_measurement=row['attempt'] in replacements,
                        recovery_id=replacements.get(row['attempt'], '')))


if __name__ == '__main__':
    main()
