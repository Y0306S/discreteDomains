"""Read completed journals and inspect the actual batch wrapper; no model/SQL calls."""
import ast
import collections
import csv
import hashlib
import json
import pickle
import sqlite3
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'batch_code'))


def quantiles(values):
    values = sorted(values)
    return {str(q): values[round((len(values)-1)*q)] for q in (0, .1, .25, .5, .75, .9, 1)}


def main():
    recipe = json.loads((ROOT/'batch_recipe.json').read_text())
    cfg = json.loads((ROOT/'fsbo_recipe.json').read_text())
    arms = collections.defaultdict(collections.Counter)
    periods = collections.defaultdict(collections.Counter)
    final_sources = collections.Counter()
    task_rows, evidence = [], []
    batch_winners = collections.Counter()
    for index, task in enumerate(recipe['tasks'], 1):
        path = ROOT/'orpo_batch10/runs'/task/'runtime.sqlite'
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
            db.execute('PRAGMA query_only=ON')
            blob = db.execute("SELECT value FROM kv WHERE key='optimization_state'").fetchone()[0]
        state = pickle.loads(blob)
        assert len(state['events']) == 77 and len(state['rows']) == 800
        counts = collections.Counter()
        prior = min(r['runtime'] for r in state['rows'][:30] if not r['censored'])
        warm_best = prior
        for event in state['events']:
            results = event['results']
            assert len(results) == 10
            eligible = [r for r in results if not r['row']['censored']]
            winner = min(eligible, key=lambda r: r['row']['runtime']) if eligible else None
            if winner and winner['row']['runtime'] < prior:
                batch_winners[winner['actual_arm']] += 1
            for result in results:
                arm, row = result['actual_arm'], result['row']
                assert row['source_phase'] == arm
                period = '31..400' if row['observation_index'] < 400 else '401..800'
                for counter in (arms[arm], periods[period+'/'+arm]):
                    counter['measurements'] += 1
                    counter['uncensored'] += not row['censored']
                    counter['censored'] += bool(row['censored'])
                    counter['status:'+result['status']] += 1
                    counter['beats_prebatch_incumbent'] += not row['censored'] and row['runtime'] < prior
                    counter['measurement_elapsed_seconds'] += row['measurement'].get('elapsed_seconds', 0)
                counts[arm+'_n'] += 1
                counts[arm+'_uncensored'] += not row['censored']
            if winner:
                prior = min(prior, winner['row']['runtime'])
        best_row = min((r for r in state['rows'] if not r['censored']), key=lambda r: r['runtime'])
        source = 'warm30' if best_row['observation_index'] < 30 else best_row['source_phase']
        final_sources[source] += 1
        counts.update(warm_best=warm_best, final_best=prior)
        assert prior == best_row['runtime']
        task_rows.append(dict(task=task, final_source_first_tie=source, **counts))
        evidence.append(dict(task=task, optimization_state_sha256=hashlib.sha256(blob).hexdigest()))
        if index % 25 == 0:
            print(f'Read {index}/200 completed journals', flush=True)

    previous = json.loads(Path('/root/reports/query_plan_validity_20261130/summary.json').read_text())
    for arm, count in arms.items():
        assert count['measurements'] == previous['counts']['accepted_'+arm]
        assert count['uncensored'] == previous['counts']['uncensored_'+arm]
        count['uncensored_percent'] = 100*count['uncensored']/count['measurements']
        count['beats_prebatch_incumbent_percent'] = 100*count['beats_prebatch_incumbent']/count['measurements']
    for count in periods.values():
        count['uncensored_percent'] = 100*count['uncensored']/count['measurements']
    macro = {}
    for arm in arms:
        rates = [100*t[arm+'_uncensored']/t[arm+'_n'] for t in task_rows if t.get(arm+'_n')]
        macro[arm] = dict(tasks=len(rates), mean_uncensored_percent=statistics.mean(rates),
                          uncensored_percent_quantiles=quantiles(rates))

    backend = ROOT/'batch_code/backends.py'
    tree = ast.parse(backend.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FSBO')
    calls = [n for n in ast.walk(cls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    constructors = [n for n in calls if n.func.attr == 'TurboState']
    update_calls = [n for n in calls if n.func.attr in ('update_state', 'update_tr_length')]
    assert len(constructors) == 1 and not update_calls
    constructor = constructors[0]
    assert not any(k.arg == 'length' for k in constructor.keywords)
    assert any(isinstance(n, ast.FunctionDef) and n.name == '__call__' and constructor in list(ast.walk(n)) for n in cls.body)
    turbo = Path(cfg['peptide_cpu'])/'lolbo/utils/bo_utils/turbo.py'
    ttree = ast.parse(turbo.read_text())
    tcls = next(n for n in ttree.body if isinstance(n, ast.ClassDef) and n.name == 'TurboState')
    default_length = next(ast.literal_eval(n.value) for n in tcls.body if isinstance(n, ast.AnnAssign) and n.target.id == 'length')
    assert default_length == .8
    sources = [backend, ROOT/'batch_code/method.py', turbo,
               Path('/root/data/cys/llmoptimizer_benchmark/tools/query_fsbo_eval.py'),
               Path('/root/data/cys/llmoptimizer_benchmark/tools/query_fsbo_model.py'),
               Path('/root/data/cys/llmoptimizer_benchmark/tools/query_vae_service.py')]
    source_checks = []
    for path in sources:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = cfg['pinned_files'].get(str(path))
        if expected:
            assert actual == expected, str(path)
        source_checks.append(dict(path=str(path), sha256=actual, recipe_pin_matches=(actual == expected) if expected else None))
    widths = [b-a for a,b in zip(cfg['lower'], cfg['upper'])]
    peptide = json.loads(Path('/root/data/logs/peptide_fsbo_feasible_search_20261122/summary.json').read_text())
    result = dict(at=datetime.now(timezone.utc).isoformat(), campaign=str(ROOT),
        cohort=dict(tasks=200, new_measurements=154000, excluded_warm=6000),
        arms=dict(arms), periods=dict(periods), per_task_sql_rates=macro,
        improving_batch_winners=dict(batch_winners), final_best_first_tie_source=dict(final_sources),
        geometry=dict(length=default_length, persisted_width_state=False, width_update_calls=0,
                      center='best uncensored canonical plan; refreshed each call',
                      raw_coordinate_half_width=4*default_length, expected_perturbed_dimensions=20,
                      normalization_width_quantiles=quantiles(widths)),
        metadata_trust_region_claim=cfg['trust_region'],
        completed_acceptance_audit=previous,
        peptide=dict(tasks=len(peptide['tasks']), proposals=sum(t['proposals'] for t in peptide['tasks']),
                     fresh=sum(t['fresh_evaluations'] for t in peptide['tasks']),
                     fresh_acquisition=sum(t['acquisition_fresh'] for t in peptide['tasks']),
                     fresh_acquisition_feasible=sum(t['fresh_feasible_acquisition'] for t in peptide['tasks'])),
        source_checks=source_checks,
        limitations=['Observed arm outcomes are confounded by adaptive arm selection and fallback routing.',
                     'Width behavior follows inspected wrapper code, not logged radius telemetry.',
                     'No new decoder, posterior, SQL or optimization experiment was run.',
                     'Saved measured elapsed times exclude proposal/model costs and may include resource failures.'])
    (OUT/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    (OUT/'source_digests.json').write_text(json.dumps(evidence, indent=2)+'\n')
    fields = sorted(set().union(*(set(t) for t in task_rows)))
    with (OUT/'per_query.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(task_rows)
    print(json.dumps({k:v for k,v in result.items() if k in ('arms','periods','improving_batch_winners','final_best_first_tie_source','geometry','peptide')}, indent=2))


if __name__ == '__main__':
    main()
