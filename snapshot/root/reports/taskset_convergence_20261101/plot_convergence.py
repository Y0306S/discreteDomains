"""Audit and plot all 200 held-out TaskSet tasks at the common 80-attempt budget."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
CAMPAIGN = Path('/root/data/cys/baseline/campaigns/taskset_bolt_semanticopt_test200_20261031')
HYBRID = Path('/root/data/cys/baseline/artifacts/taskset_llm_fsbo_test200_20261031')
PRIOR = Path('/root/reports/taskset_convergence_20261008_fsbo')
HISTORICAL = Path('/root/data/logs/taskset_major_families_cpu_20260929')
BASE_METHODS = ['random', 'tpe', 'lolbo', 'rgpe', 'fsbo', 'fsbo_minmax']
LIVE_METHODS = ['orpo_fsbo', 'bolt', 'semanticopt']
METHODS = BASE_METHODS + LIVE_METHODS
LABELS = dict(random='Random search', tpe='TPE', lolbo='LOLBO', rgpe='RGPE',
              fsbo='FSBO (original)', fsbo_minmax='FSBO (minmax)',
              orpo_fsbo='ORPO + FSBO', bolt='BOLT', semanticopt='SemanticOPT')
COLORS = dict(random='#9299A3', tpe='#0072B2', lolbo='#BB6826', rgpe='#8070A7',
              fsbo='#789A68', fsbo_minmax='#009E73', orpo_fsbo='#CE385E',
              bolt='#6C40BB', semanticopt='#009FB6')
STYLES = dict(random=':', tpe='--', lolbo='--', rgpe=':', fsbo=':',
              fsbo_minmax='--', orpo_fsbo='-', bolt='-', semanticopt='-')
PROTOCOL = dict(training_steps=1000, eval_every_n=1000, num_replicas=1)
METRIC = 'min_normalized_valid_outer'
sys.path.insert(0, str(CAMPAIGN / 'code'))
from campaign_io import verify_campaign


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_objective(task, objective, info, baselines):
    assert math.isfinite(objective) and 0 <= objective <= 1, (task, objective)
    assert info['protocol'] == PROTOCOL and info['objective_metric'] == METRIC, task
    assert math.isclose(info['best_val_reference'], baselines[task]['best_val'], abs_tol=1e-10)
    assert math.isclose(objective, info[METRIC], rel_tol=1e-10, abs_tol=1e-12)
    initial, minimum, reference = (info['mean_init_valid_outer'], info['mean_min_valid_outer'],
                                   info['best_val_reference'])
    expected = 1.0 if initial <= reference else min(1.0, max(0.0, (minimum-reference)/(initial-reference)))
    assert math.isclose(objective, expected, rel_tol=1e-10, abs_tol=1e-12), (task, objective, expected)


def main():
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    signature = verify_campaign(CAMPAIGN)
    split = read(CAMPAIGN / 'assets/test200.json')
    tasks = sorted(split['test'])
    assert len(tasks) == len(set(tasks)) == 200 and not set(tasks) & set(split['train'])
    old_split = read(HISTORICAL / 'split.json')
    assert set(tasks) <= set(old_split['test']) and not set(tasks) & set(old_split['train'])
    baselines = read(CAMPAIGN / 'assets/task_baselines.json')['tasks']
    historical_baselines = read(HISTORICAL / 'task_baselines.json')['tasks']
    assert all(baselines[t]['best_val'] == historical_baselines[t]['best_val'] for t in tasks)
    curves = {m: {} for m in METHODS}
    per_trial, sources, failures, recovery_tasks = [], [], [], []

    # Reuse the previously audited per-task snapshot, restrict it to test200,
    # and independently reproduce all six old 210-task aggregate curves.
    old_rows = list(csv.DictReader((PRIOR / 'per_task_curves.csv').open()))
    all_old = {m: {} for m in BASE_METHODS}
    for row in old_rows:
        method, task = row['method'], row['task']
        assert method in BASE_METHODS and int(row['seed']) == 1
        all_old[method].setdefault(task, []).append(row)
    old_aggregate = list(csv.DictReader((PRIOR / 'convergence.csv').open()))
    for method in BASE_METHODS:
        assert len(all_old[method]) == 210
        for task, rows in all_old[method].items():
            assert [int(x['round']) for x in rows] == list(range(1, 101))
            best = 1.0
            values = []
            for row in rows:
                success = row['successful'] == 'True'
                raw = float(row['recorded_objective'])
                if success:
                    assert math.isfinite(raw) and 0 <= raw <= 1
                    best = min(best, raw)
                assert math.isclose(best, float(row['best_normalized_loss']), abs_tol=1e-12)
                assert math.isclose(1-best, float(row['best_normalized_score']), abs_tol=1e-12)
                values.append(1-best)
                if task in tasks:
                    per_trial.append(dict(task=task, method=method, round=int(row['round']),
                        successful=success, objective=raw if success else None,
                        best_normalized_score=1-best, replacement_measurement=False,
                        trajectory_has_recovery=False))
            if task in tasks:
                curves[method][task] = np.asarray(values)
        reproduced = np.asarray([[float(x['best_normalized_score']) for x in rows]
                                 for rows in all_old[method].values()]).mean(axis=0)
        expected = sorted([x for x in old_aggregate if x['method'] == method], key=lambda x: int(x['round']))
        assert len(expected) == 100
        assert np.allclose(reproduced, [float(x['mean_best_normalized_score']) for x in expected], atol=1e-12, rtol=0)
    print('Validated baseline snapshot and reproduced all 600 prior aggregate points.', flush=True)

    split_hash = sha(CAMPAIGN / 'assets/test200.json')
    for task in tasks:
        path = HYBRID / 'test' / task / 'llm_fsbo/seed1/history.json'
        content = path.read_bytes()
        history = json.loads(content)
        meta = history['meta_info']
        assert history['task_id'] == task and meta['domain'] == 'taskset'
        assert meta['seed'] == 1 and meta['budget'] == 100 and not meta['dummy']
        assert meta['protocol'] == PROTOCOL and meta['objective_metric'] == METRIC
        assert meta['split_sha256'] == split_hash and meta['fsbo_scaling'] == 'minmax'
        best, values, compact = 1.0, [], []
        for attempt, row in enumerate(history['observations'], 1):
            raw = float(row['objectives'][0])
            success = row['trial_state'] == 0 and math.isfinite(raw)
            if success:
                check_objective(task, raw, row['extra_info']['info'], baselines)
                best = min(best, raw)
            else:
                failures.append(dict(method='orpo_fsbo', task=task, round=attempt, status=str(row['trial_state'])))
            values.append(1-best)
            record = dict(task=task, method='orpo_fsbo', round=attempt, successful=success,
                objective=raw if success else None, best_normalized_score=1-best,
                replacement_measurement=False, trajectory_has_recovery=False)
            per_trial.append(record)
            compact.append(record)
        assert 0 < len(values) <= 100
        curves['orpo_fsbo'][task] = np.asarray(values)
        sources.append(dict(task=task, method='orpo_fsbo', path=str(path),
                            snapshot_sha256=hashlib.sha256(content).hexdigest(), attempts=len(values)))
    print('Validated current ORPO + FSBO observations.', flush=True)

    for method in ['bolt', 'semanticopt']:
        for task in tasks:
            path = CAMPAIGN / 'results' / method / (task + '.sqlite')
            if not path.exists():
                curves[method][task] = np.asarray([])
                continue
            with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=30) as db:
                db.execute('BEGIN')
                state = {k: json.loads(v) for k, v in db.execute(
                    "SELECT key,value FROM state WHERE key IN ('identity','completion','paused','operator_recoveries')")}
                rows = list(db.execute("SELECT attempt,json_extract(payload,'$.evaluation'),json_extract(payload,'$.best_objective') FROM rounds ORDER BY attempt"))
            assert state['identity'] == dict(campaign=signature, task_id=task, method=method, seed=1)
            replacements = {x['attempt'] for x in state.get('operator_recoveries', [])}
            if replacements:
                recovery_tasks.append(dict(method=method, task=task, replacement_attempts=sorted(replacements)))
            best, values, compact = 1.0, [], []
            for number, (attempt, payload, stored_best) in enumerate(rows, 1):
                assert attempt == number
                result = json.loads(payload)
                success = result['status'] == 'success'
                assert result['status'] in ('success', 'failure', 'timeout')
                raw = result.get('objective')
                if success:
                    check_objective(task, raw, result['info'], baselines)
                    best = min(best, raw)
                else:
                    failures.append(dict(method=method, task=task, round=attempt, status=result['status']))
                if stored_best is not None:
                    assert math.isclose(best, stored_best, abs_tol=1e-12)
                values.append(1-best)
                record = dict(task=task, method=method, round=attempt, successful=success,
                    objective=raw if success else None, best_normalized_score=1-best,
                    replacement_measurement=attempt in replacements,
                    trajectory_has_recovery=bool(replacements))
                per_trial.append(record)
                compact.append(record)
            assert len(values) <= 100
            if state.get('completion'):
                assert len(values) == 100
            curves[method][task] = np.asarray(values)
            sources.append(dict(task=task, method=method, path=str(path),
                snapshot_sha256=digest(compact), attempts=len(values), paused=bool(state.get('paused'))))
        print('Validated live ledger:', method, flush=True)

    horizon = 80
    assert all(len(curves[m][t]) >= horizon for m in METHODS for t in tasks)
    control = read(CAMPAIGN/'services/round80_status.json')
    assert control['all_reached_limit'] and control['drained']
    aggregates, coverage_rows, summary = [], [], {}
    for method in METHODS:
        lengths = [len(curves[method][t]) for t in tasks]
        common = min(lengths)
        matrix = np.asarray([curves[method][t][:common] for t in tasks])
        assert matrix.shape[0] == 200 and np.all(np.isfinite(matrix))
        assert np.all(np.diff(matrix, axis=1) >= -1e-12)
        mean = matrix.mean(axis=0)
        method_trials = [row for row in per_trial if row['method'] == method]
        prefix = [row for row in method_trials if row['round'] <= horizon]
        summary[method] = dict(label=LABELS[method], recorded_attempts=sum(lengths),
            tasks_reached80=sum(n >= horizon for n in lengths), tasks_reached100=sum(n == 100 for n in lengths),
            minimum_evaluations=common, plotted_attempts=200*horizon,
            failures_first80=sum(not row['successful'] for row in prefix),
            mean_best_score_round80=float(mean[horizon-1]),
            mean_best_loss_round80=float(1-mean[horizon-1]),
            replacements_first80=sum(row['replacement_measurement'] for row in prefix))
        for attempt in range(common):
            aggregates.append(dict(method=method, round=attempt+1, n_tasks=200,
                included_in_common80=attempt < horizon,
                mean_best_normalized_score=float(mean[attempt]),
                mean_best_normalized_loss=float(1-mean[attempt]),
                task_standard_deviation=float(matrix[:,attempt].std(ddof=1))))
        for attempt in range(1,101):
            coverage_rows.append(dict(method=method, round=attempt,
                                      n_tasks=sum(n >= attempt for n in lengths)))
    csv_write(OUT/'per_task_curves.csv', per_trial)
    csv_write(OUT/'convergence.csv', aggregates)
    csv_write(OUT/'coverage.csv', coverage_rows)
    csv_write(OUT/'round80_scores.csv', [dict(method=m, **summary[m]) for m in
        sorted(METHODS, key=lambda m: -summary[m]['mean_best_score_round80'])])
    np.savez_compressed(OUT/'common80_per_task.npz', task_ids=np.asarray(tasks),
        **{m:np.asarray([curves[m][t][:horizon] for t in tasks]) for m in METHODS})

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
        'svg.fonttype':'none','axes.titleweight':'bold'})
    def draw(filename, methods, limit, title, footer, zoom=False):
        fig, ax = plt.subplots(figsize=(12.8,7.4), facecolor='white')
        for method in methods:
            end = min(limit, summary[method]['minimum_evaluations'])
            values = np.asarray([curves[method][t][:end] for t in tasks]).mean(axis=0)
            label = LABELS[method]
            if limit == 80:
                label += f'  {values[-1]:.3f}'
            elif end < limit:
                label += f' (ends at {end})'
            ax.plot(np.arange(1,end+1), values, color=COLORS[method],
                linestyle=STYLES[method], linewidth=2.8 if method in LIVE_METHODS else 1.7,
                alpha=1 if method in LIVE_METHODS else .85, label=label)
        ax.set(xlim=(1,limit), ylim=((.65,1.005) if zoom else (0,1.02)),
            xlabel='Evaluation attempts per task',
            ylabel='Mean best normalized validation score\nHigher is better')
        ax.set_xticks(([1,10,20,40,60,80] if limit == 80 else [1,10,20,40,60,80,100]))
        ax.grid(axis='y', alpha=.18)
        ax.legend(loc='lower right', ncol=3 if len(methods)>4 else 1,
            frameon=False, fontsize=9.5,
            title='Score at attempt 80' if limit == 80 else None, title_fontsize=10)
        fig.suptitle(title, fontsize=18, weight='bold', y=.965)
        fig.text(.5,.905,'Same 200 held-out tasks · seed 1 · 1,000 training steps per evaluation',
                 ha='center', color='#555555', fontsize=11)
        fig.text(.5,.04,footer,ha='center',fontsize=9.5,color='#555555')
        fig.subplots_adjust(left=.105,right=.975,top=.85,bottom=.17)
        for ext in ['png','pdf','svg']:
            fig.savefig(OUT/f'{filename}.{ext}',dpi=200)
        plt.close(fig)
    common_note = ('Equal task weights; all methods have 80 observed attempts per task. No padding or task filtering.\n'
        'Failures retain the previous incumbent; audited replacement measurements are included.')
    draw('taskset_convergence_round80',METHODS,80,
         'TaskSet convergence · updated BOLT and SemanticOPT',common_note)
    draw('taskset_convergence_round80_zoom',METHODS,80,
         'TaskSet convergence · round-80 comparison (zoomed)',common_note,zoom=True)
    draw('taskset_llm_comparison_round80',LIVE_METHODS,80,
         'TaskSet convergence · ORPO + FSBO, BOLT and SemanticOPT',common_note)
    draw('taskset_convergence_observed',METHODS,100,
         'TaskSet convergence · fully observed horizon on all 200 tasks',
         'Each curve ends at its minimum observed task length. BOLT and SemanticOPT stop at round 80.\n'
         'Results after round 80 are not a common-budget comparison across all methods.')

    replacement_count = sum(row['replacement_measurement'] for row in per_trial)
    replacement_common = sum(row['replacement_measurement'] and row['round'] <=80 for row in per_trial)
    input_paths = [Path(__file__),PRIOR/'manifest.json',PRIOR/'per_task_curves.csv',
        PRIOR/'convergence.csv',CAMPAIGN/'assets/test200.json',CAMPAIGN/'assets/task_baselines.json',
        CAMPAIGN/'protocol.json',HISTORICAL/'split.json',HISTORICAL/'task_baselines.json',
        CAMPAIGN/'maintenance_revisions.json',CAMPAIGN/'services/round80_status.json']
    metadata = dict(snapshot_started_at=started,
        generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        test_tasks=tasks,n_tasks=200,common_horizon=80,methods=METHODS,progress=summary,
        protocol=PROTOCOL,objective_metric=METRIC,seed=1,campaign_identity=signature,
        family_counts=dict(Counter(t.rsplit('_seed',1)[0] for t in tasks)),
        scoring='1 minus cumulative minimum successful normalized validation objective; equal task weights',
        failure_policy='Failures/timeouts consume an attempt and retain incumbent; score zero before first success',
        missing_policy='No missing attempts in the common80 cohort; never pad or extend trajectories',
        uncertainty='Single seed; no population confidence interval claimed',
        failures=failures,audited_recovery_tasks=recovery_tasks,
        replacement_measurements_all=replacement_count,replacement_measurements_first80=replacement_common,
        recovery_caveat='Replacement measurements are new stochastic draws after earlier lost outcomes; extra physical executions and row flags retained',
        validation=dict(prior_aggregate_points_reproduced=600,train_test_disjoint=True,
            test200_subset_of_old_test210=True,task_baseline_values_identical=True,
            successful_objectives_recomputed=True,all_curves_monotone=True,
            transactional_sqlite_reads=True,common_cohort_all_200_tasks=True,
            all_methods_reached80=True,failed_attempts_have_no_synthetic_objective=True),
        sources=sources,input_sha256={str(p):sha(p) for p in input_paths})
    outputs=[p for p in OUT.iterdir() if p.suffix in ('.csv','.npz','.png','.pdf','.svg')]
    metadata['output_sha256']={p.name:sha(p) for p in outputs}
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    table='\n'.join(f'| {LABELS[m]} | {summary[m]["mean_best_score_round80"]:.4f} | '
        f'{summary[m]["failures_first80"]} |' for m in
        sorted(METHODS,key=lambda m:-summary[m]['mean_best_score_round80']))
    (OUT/'README.md').write_text(f'''# TaskSet convergence with completed BOLT and SemanticOPT results

Generated {metadata['generated_at']} China time. Read-only analysis; production campaigns and task ledgers were not changed.

![TaskSet convergence](taskset_convergence_round80.png)

The main figure compares nine methods on exactly the same **200 held-out tasks**, using their first **80 recorded evaluation attempts**. Every method has full coverage. This replaces the earlier completion-selected 36-task, 100-attempt comparison with an all-task common-budget comparison. No task is dropped, no trajectory is padded, and attempts above 80 are excluded from the main plot.

The score is `1 - min_normalized_valid_outer`, best-so-far within each task, averaged with equal task weights. Higher is better. This is the saved validation objective on held-out task IDs, not a separately computed final test-loss statistic. There is no extra minmax transform or trimming.

| Method | Mean best score at attempt 80 | Failed attempts in first 80 |
| --- | ---: | ---: |
{table}

BOLT saved {summary['bolt']['recorded_attempts']:,} attempts; SemanticOPT saved {summary['semanticopt']['recorded_attempts']:,}. All 200 tasks in each method reached the user-requested round-80 limit, while some had already reached later rounds before the limit was applied. The plots do not treat 80-round stopping as completion of the original 100-round protocol.

SemanticOPT has {sum(x['method']=='semanticopt' for x in failures)} failed evaluations in its full saved trajectories. Failures consume attempts and retain the previous incumbent; they are not treated as successful measurements. Evaluator faults previously identified include JSON-loading and module-import errors. The curve therefore describes the recorded campaign including these faults; it is not a fault-free rerun.

There are {replacement_count} audited replacement measurements in the saved live trajectories, of which {replacement_common} occur within the plotted first 80 attempts. These were new stochastic draws replacing outcomes lost to an earlier writer fault, with extra physical execution. Their task IDs and attempt flags are retained in `manifest.json` and `per_task_curves.csv`.

The historical six baselines reuse the previously audited 210-task snapshot restricted to the exact current 200 task IDs. All 600 previous aggregate points were independently reproduced. Current successful objectives were recomputed from raw normalization inputs, and protocol, seed, split, task identity and baseline-reference consistency were checked. Every extracted curve is finite and monotone. SQLite ledgers were read in individual transactions.

Files include a zoomed comparison, a three-method LLM comparison, and an observed-horizon view through attempt 100. The observed-horizon view stops each method at its fully observed common length; values after 80 are not a nine-method comparison. PNG, PDF and SVG are available for every figure. `convergence.csv`, `round80_scores.csv`, `coverage.csv`, `per_task_curves.csv` and `common80_per_task.npz` contain the extracted data. `manifest.json` records source paths, hashes and validation checks. Only one seed is used, so no population confidence interval is claimed.

BORA is still running and is not included in this completed common-budget plot.

Reproduce: `/root/data/cys/baseline/envs/bl_taskset_lolbo/bin/python {Path(__file__).resolve()}`.
''')
    print(json.dumps(dict(output=str(OUT),tasks=200,horizon=80,progress=summary,
                         replacements_all=replacement_count,replacements_first80=replacement_common),indent=2),flush=True)


if __name__ == '__main__':
    main()
