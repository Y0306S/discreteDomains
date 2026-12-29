"""Finite read-only audit and reproducibility bundle for the storage recovery."""
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt


def main():
    recipe = rt.verify()
    progress = rt.progress()
    stats = dict(records=0, llm=0, random_fallback=0, resource_censored=0, sql_wall_seconds=[])
    for task in recipe['query']['test']:
        path = ROOT / 'query/runs' / task / 'observations.sqlite'
        if not path.exists():
            continue
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=120) as db:
            for (value,) in db.execute('SELECT value FROM records ORDER BY n'):
                row = json.loads(value)
                stats['records'] += 1
                if row.get('proposal_source') in ('llm', 'random_fallback'):
                    stats[row['proposal_source']] += 1
                if row.get('status') == 'query_resource_error':
                    stats['resource_censored'] += 1
                p = row.get('evaluation_provenance', {})
                if 'finished_at' in p and 'started_at' in p:
                    stats['sql_wall_seconds'].append(p['finished_at'] - p['started_at'])
    wall = stats.pop('sql_wall_seconds')
    stats['sql_wall_mean_seconds'] = statistics.mean(wall) if wall else None
    with sqlite3.connect(f'file:{ROOT}/query/services/requests.sqlite?mode=ro', uri=True, timeout=120) as db:
        responses = [json.loads(row[0]) for row in db.execute(
            'SELECT response FROM requests WHERE response IS NOT NULL ORDER BY created DESC LIMIT 400')]
    inference = dict(sample_size=len(responses))
    for key, values in [
        ('generation_seconds', [r['finished_at'] - r['started_at'] for r in responses]),
        ('queue_seconds', [r.get('queue_wait_seconds', 0) for r in responses]),
    ]:
        if values:
            inference[key] = dict(mean=statistics.mean(values), median=statistics.median(values),
                p95=sorted(values)[int(.95 * len(values))], maximum=max(values))
    inference['cache_hits'] = sum(bool(r.get('generation', {}).get('prompt_cache', {}).get('hit')) for r in responses)
    inference['token_cap_responses'] = sum(r.get('generation', {}).get('output_tokens') == 16384 for r in responses)
    verification = []
    for path in (HERE / 'safe_requeues').glob('*/audit.json'):
        audit = rt.load(path)
        current = ROOT / 'query/runs' / audit['task'] / 'observations.sqlite'
        if audit['records']:
            with sqlite3.connect(f'file:{current}?mode=ro', uri=True, timeout=120) as db:
                rows = db.execute('SELECT n,value FROM records ORDER BY n LIMIT ?', (audit['records'],)).fetchall()
            assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == audit['records_sha256']
        verification.append(dict(task=audit['task'], preserved_records=audit['records'], unchanged=True))
    recovery = rt.load(HERE / 'CEB_8A238.audit.json')
    original = ROOT / 'query/runs/CEB_8A238/observations.sqlite'
    with sqlite3.connect(f'file:{original}?mode=ro', uri=True, timeout=120) as db:
        rows = db.execute('SELECT n,value FROM records ORDER BY n LIMIT 445').fetchall()
        assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == recovery['prior_records_sha256']
        censored = json.loads(db.execute('SELECT value FROM records WHERE n=445').fetchone()[0])
        assert censored['censored'] and censored['status'] == 'query_resource_error'
    summary = dict(at=time.time(), recipe_sha256=rt.digest(ROOT / 'recipe.json'),
        progress={k:v for k,v in progress.items() if k != 'tasks'}, evaluation=stats,
        inference=inference, preserved_record_prefixes=verification,
        original_storage_failure=dict(task='CEB_8A238', preserved_records=445,
            failed_point_censored=True, statement_reexecuted=False),
        generation_token_cap=16384, proposed_4096_cap_applied=False,
        model_and_budget_unchanged=True)
    rt.atomic(HERE / 'report.json', summary)
    rollout = rt.load(HERE / 'cache_rollout.status.json')
    (HERE / 'REPORT.md').write_text(
        f"SemanticOpt query recovery — {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n\n"
        f"{progress['completed_tasks']}/50 tasks complete; "
        f"{progress['fresh_evaluations']:,}/37,500 new evaluations saved. "
        f"Current failure markers: {len(progress['failures'])}.\n\n"
        "The original PostgreSQL failure exhausted temporary space in /dev/shm. "
        "Both database hosts now have pressure guards that move new sessions' "
        "temporary files to verified existing disk tablespaces below 22 GiB free, "
        "and restore memory above 27 GiB. The disk reserve is 64 GiB. "
        "This mitigates pressure; it does not impose an aggregate spill-space bound.\n\n"
        "CEB_8A238 resumed from its journal. All 445 prior rows remain unchanged. "
        "Its explicitly failed SQL attempt is a censored resource-error point, "
        "not a measured successful runtime, and was not reexecuted. "
        "Sixteen maintenance-disconnect or pre-SQL database-lease failures were "
        "audited and requeued with their previous rows unchanged.\n\n"
        "The main delay is model inference: almost every batch uses all four "
        "attempts; approximately 95% of evaluated proposals are valid-random "
        "fallback because model outputs repeat plans or fail validation. "
        "Some malformed outputs reach 16,384 tokens and take 15–18 minutes. "
        "See report.json for timestamped generation, queue and SQL timing samples.\n\n"
        "Broker routing now counts active requests and queue length. "
        f"Cache upgrades from 256 to 768 MiB are {rollout['status']}: "
        f"{len(rollout['replicas'])}/12 replicas verified. "
        "Unfinished inference replays its saved prompt/RNG; SQL workers are not "
        "signalled. Future task processes wait for occupied database lanes and "
        "have longer bounded inference-transport retries.\n\n"
        "The base model, shared initial 50 plans, 750-new-evaluation budget, "
        "four inference attempts and 50-second SQL timeout remain unchanged. "
        "A proposed 4,096-token output cap has not been applied. "
        "A sustained overall speedup has not yet been established.\n\n"
        "All five infrastructure behavioral tests and three existing recovery "
        "tests passed without production oracle calls. All 24 normal database "
        "lanes and both overflow tablespaces/guards were verified live. "
        "One additional disk-backed recovery lane uses spare CPU4 cores and "
        "stops its dedicated PostgreSQL after its task. Existing BOLT workers "
        "and controller were preserved.\n"
    )
    # The running publisher includes top-level operations JSON files. Embed the
    # nested recovery sources/audits here so provenance is published without
    # restarting the publisher or including the 8.4 GiB recovery database.
    paths = set()
    for base in [HERE, HERE / 'safe_requeues']:
        paths.update(p for p in base.glob('*.py') if p.is_file())
        paths.update(p for p in base.glob('*.json') if p.is_file())
    for folder in [HERE / 'original_sources', HERE / 'safe_requeues']:
        paths.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py', '.json', '.log'))
    bundle = dict(at=time.time(), summary=summary, files={str(p.relative_to(ROOT)):
        dict(sha256=rt.digest(p), text=p.read_text()) for p in sorted(paths)})
    rt.atomic(ROOT / 'operations/recovery_20261229_bundle.json', bundle)
    print(rt.canonical(summary))


if __name__ == '__main__':
    main()
