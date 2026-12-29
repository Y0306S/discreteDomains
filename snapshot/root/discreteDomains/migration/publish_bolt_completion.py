#!/usr/bin/env python3
"""Wait for all measured BOLT results, then capture and verify a fresh Hub snapshot."""
import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

from hf_models import write_json
from hf_results import capture, upload


def validate_completed(campaign):
    recipe = json.loads((campaign/'recipe.json').read_text())
    tasks = recipe['tasks']
    if len(tasks) != 200 or len(set(tasks)) != 200:
        raise ValueError('Expected the original 200 BOLT tasks')
    completed = sum((campaign/'runs'/task/'complete.json').exists() for task in tasks)
    if completed != len(tasks):
        return completed, None
    fallback_counts = {}
    for task in tasks:
        result = json.loads((campaign/'runs'/task/'complete.json').read_text())
        if (result.get('status') != 'complete' or result.get('attempts') != 770
                or len(result['rows']) != 800 or len(result['rounds']) != 77
                or result['identity']['task'] != task):
            raise ValueError('Incomplete or inconsistent BOLT result: '+task)
        if any(not math.isfinite(row['runtime']) or row['runtime'] <= 0
               for row in result['rows']):
            raise ValueError('Invalid measured runtime: '+task)
        fallback_counts[task] = sum(row.get('proposal_source') == 'random_feasible_fallback'
                                    for row in result['rows'])
    return completed, dict(tasks=200, evaluations=160000, rows_per_task=800,
                          random_fallback_proposals=fallback_counts)


def prepare_final(campaign, operations, stage, audit):
    stage.mkdir(parents=True, exist_ok=True)
    index_path = stage/'results-index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
    else:
        index = dict(schema_version=1, roots=[], completion_audit=audit,
                     scope='completed-query-bolt')
    known = {item['source'] for item in index['roots']}
    for root in [campaign, operations]:
        if str(root) in known:
            continue
        label = root.name+'-'+hashlib.sha256(str(root).encode()).hexdigest()[:8]
        index['roots'].append(capture(root, stage/(label+'.tar.gz')))
        write_json(index_path, index)
    index['capture_completed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(index_path, index)
    write_json(stage/'completion-audit.json', audit)
    (stage/'README.md').write_text(
        '---\ntags:\n- optimization\n- discreteDomains\n---\n\n'
        '# Completed query BOLT campaign\n\n'
        '200 tasks, 800 measured observations per task: 30 reused BOLT warm starts '
        'and 770 continuation measurements. Random valid unique fallback proposals '
        'are explicitly recorded in each task trajectory and provenance ledger. '
        'The fallback is a user-authorized amendment to the original algorithm. '
        'Capture manifests and results-index.json preserve source paths, hashes '
        'and completion counts. Final frozen models are separate model repositories.\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--operations', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--interval', type=int, required=True)
    parser.add_argument('--repo-id', default='shansoround/discrete-domains-results')
    parser.add_argument('--prefix', default='completed-query-bolt-20261129')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('Interval must be positive')
    args.state.mkdir(parents=True, exist_ok=True)
    lock = (args.state/'publisher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.monotonic()
    ticks = Path('/proc/self/stat').read_text().rsplit(') ', 1)[1].split()[19]

    def status(state, **fields):
        write_json(args.state/'state.json', dict(
            loop_id='bolt-final-huggingface-20261129', job='Publish completed BOLT results',
            state=state, pid=os.getpid(), start_ticks=ticks, interval_seconds=args.interval,
            mechanism='Detached Python process with exclusive flock; finite completion gate',
            timezone='Asia/Shanghai', campaign=str(args.campaign),
            last_finish=time.time(), chat_notifications=False, **fields))

    while not (args.state/'STOP').exists():
        receipt = args.state/'hf-results-publication.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if (saved.get('verified') and saved.get('repo_id') == args.repo_id
                    and saved.get('prefix') == args.prefix):
                status('complete', receipt=str(receipt), next_due=None)
                return
        try:
            count, audit = validate_completed(args.campaign)
            if audit is None:
                status('waiting_for_completion', completed_tasks=count, total_tasks=200)
            else:
                status('capturing', completed_tasks=count)
                prepare_final(args.campaign, args.operations, args.state/'hf', audit)
                status('uploading', completed_tasks=count)
                upload(args.state/'hf', args.repo_id, args.prefix)
                status('complete', receipt=str(receipt), next_due=None)
                return
        except Exception as exc:
            # Exception messages may contain signed URLs; log the type only.
            status('retry_pending', error_type=type(exc).__name__)
        elapsed = time.monotonic()-started
        due = started+(int(elapsed//args.interval)+1)*args.interval
        current = json.loads((args.state/'state.json').read_text())
        current['next_due'] = time.time()+max(0, due-time.monotonic())
        write_json(args.state/'state.json', current)
        while time.monotonic() < due and not (args.state/'STOP').exists():
            time.sleep(min(1, max(0, due-time.monotonic())))
    status('stopped', next_due=None)


if __name__ == '__main__':
    main()
