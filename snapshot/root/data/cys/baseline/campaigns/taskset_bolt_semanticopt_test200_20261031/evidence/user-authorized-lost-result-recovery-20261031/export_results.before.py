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
               'normalized_score', 'best_objective', 'best_perf', 'best_normalized_score', 'elapsed_seconds', 'config']
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for path in sorted((ROOT / 'results').glob('*.sqlite')):
            with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
                for (payload,) in db.execute('SELECT payload FROM rounds ORDER BY attempt'):
                    row = json.loads(payload)
                    evaluation, best = row['evaluation'], row['best_objective']
                    writer.writerow(dict(task_id=path.stem, method='semanticopt', evaluation=row['attempt'],
                        status=row['status'], timeout=row['timeout'], objective=evaluation.get('objective'),
                        perf=evaluation.get('perf'), normalized_score=evaluation.get('normalized_score'),
                        best_objective=best, best_perf=row['best_perf'],
                        best_normalized_score=1 - best if best is not None else None,
                        elapsed_seconds=evaluation.get('elapsed_seconds'), config=json.dumps(row['config'], sort_keys=True)))


if __name__ == '__main__':
    main()
