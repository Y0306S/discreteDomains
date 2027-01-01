"""Audit the pinned public stock-Qwen query export without executing SQL."""
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'query_deps')]
from query_data import canonicalize, plan_key
from query_protocol import atomic, digest


def main():
    source = ROOT / 'operations/hf_source_search/stock_qwen'
    manifest = json.loads((source / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = source / name
        assert path.stat().st_size == expected['bytes'], name
        assert digest(path) == expected['sha256'], name
    archive = source / 'measured_observations.jsonl.gz'
    assert digest(archive) == '7276993213e496e70e9f4217eb36ab2faa3bae2ed9e5a7c525f7fdb8a30779ea'
    order_path = ROOT.parent / 'bolt_online_cumulative50_qwen35_20261222/task_order.json'
    order = json.loads(order_path.read_text())['domains']['query']['cohorts'][0]
    assert len(order) == len(set(order)) == 50
    launch = json.loads((source / 'launch_manifest.json').read_text())
    planned = [t for tasks in launch['hosts'].values() for t in tasks]
    assert len(planned) == len(set(planned)) == 200
    assert set(order) <= set(planned)
    task_counts = collections.Counter()
    phases = collections.Counter()
    hosts = collections.Counter()
    censored = collections.Counter()
    issues = []
    seen = collections.defaultdict(set)
    first_distinct_exact = collections.Counter()
    task_hashes = collections.defaultdict(hashlib.sha256)
    with gzip.open(archive, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            task = row['task_id']
            index = row['observation_index']
            assert task in planned and index == task_counts[task], (task, index)
            runtime = row['runtime']
            assert type(runtime) in (int, float) and math.isfinite(runtime) and runtime > 0
            measurement = row['measurement']
            assert runtime == measurement['runtime']
            assert bool(row['censored']) == bool(measurement['censored'])
            task_counts[task] += 1
            task_hashes[task].update(line.encode())
            phases[row['source_phase']] += 1
            hosts[measurement['evaluation_host']] += 1
            censored[task] += bool(row['censored'])
            try:
                canonical = canonicalize(task, row['plan'], strict=True)
                key = plan_key(canonical)
                if not row['censored'] and key not in seen[task]:
                    first_distinct_exact[task] += 1
                    seen[task].add(key)
            except Exception as exc:
                issues.append(dict(task=task, observation_index=index,
                                   error=f'{type(exc).__name__}: {exc}'))
    available = [t for t in order if task_counts[t] == 800]
    missing = [t for t in order if task_counts[t] != 800]
    report = dict(
        at=time.time(), source=json.loads((source / 'hf_provenance.json').read_text()),
        archive_sha256=digest(archive), export_hashes_verified=True,
        method=launch['method'], planned_tasks=len(planned), exported_tasks=len(seen),
        measured_observations=sum(task_counts.values()), evaluations_per_task=800,
        exported_task_counts=dict(task_counts), exported_hosts=dict(hosts), phases=dict(phases),
        censored_observations=sum(censored.values()),
        distinct_uncensored_by_task=dict(first_distinct_exact),
        source_task_record_sha256={t: h.hexdigest() for t, h in task_hashes.items()},
        strict_plan_validation_errors=issues,
        cohort_order_path=str(order_path), cohort_order_sha256=digest(order_path),
        selected_cohort=order, available_cohort_tasks=available, missing_cohort_tasks=missing,
        missing_tasks_by_launch_host={host: [t for t in tasks if t in missing]
                                     for host, tasks in launch['hosts'].items()},
        full_cohort_ready=not missing and not issues,
        training_launched=False, oracle_calls=0,
        conclusion='The launch planned 200 tasks; the public export contains one completed 100-task shard. '
                   'The fixed first50 cohort has 30 available and 20 missing stock-Qwen histories. '
                   'Do not replace the missing tasks with another method or silently train on 30.')
    atomic(ROOT / 'reports/stock_qwen_hf_source_audit.json', report)
    atomic(ROOT / 'assets/online_cohort_selection.json', dict(
        tasks=order, source='existing online first50 query cohort',
        order_path=str(order_path), order_sha256=digest(order_path),
        available=available, missing=missing, ready=report['full_cohort_ready']))
    print(json.dumps({k: report[k] for k in (
        'exported_tasks', 'measured_observations', 'exported_hosts',
        'censored_observations', 'full_cohort_ready', 'missing_cohort_tasks')}, indent=2))
    print('strict_plan_validation_errors', len(issues))


if __name__ == '__main__':
    main()
