"""Snapshot live TaskSet ledgers and draw fixed-cohort convergence comparisons."""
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

    shared = [task for task in tasks if all(len(curves[m][task]) == 100 for m in METHODS)]
    assert shared, 'No complete matched cohort yet'
    cohort_methods = dict(matched_complete=METHODS, all_test200=METHODS)
    aggregates, coverage_rows, summary = [], [], {}
    for method in METHODS:
        lengths = [len(curves[method][t]) for t in tasks]
        summary[method] = dict(label=LABELS[method], attempts=sum(lengths),
            tasks_started=sum(n>0 for n in lengths), tasks_complete=sum(n==100 for n in lengths),
            minimum_evaluations=min(lengths), recovered_trajectories=sum(x['method']==method for x in recovery_tasks))
        for attempt in range(1, 101):
            coverage_rows.append(dict(method=method, round=attempt, n_tasks=sum(n>=attempt for n in lengths)))
        for cohort, cohort_tasks in [('matched_complete', shared), ('all_test200', tasks)]:
            horizon = min(len(curves[method][t]) for t in cohort_tasks)
            if not horizon:
                continue
            matrix = np.asarray([curves[method][t][:horizon] for t in cohort_tasks])
            assert np.all(np.isfinite(matrix)) and np.all(np.diff(matrix, axis=1)>=-1e-12)
            mean = matrix.mean(axis=0)
            for attempt in range(horizon):
                aggregates.append(dict(cohort=cohort, method=method, round=attempt+1,
                    n_tasks=len(cohort_tasks), mean_best_normalized_score=float(mean[attempt]),
                    mean_best_normalized_loss=float(1-mean[attempt]),
                    standard_error=float(matrix[:, attempt].std(ddof=1)/math.sqrt(len(cohort_tasks)))))
    csv_write(OUT/'per_task_curves.csv', per_trial)
    csv_write(OUT/'convergence.csv', aggregates)
    csv_write(OUT/'coverage.csv', coverage_rows)
    csv_write(OUT/'progress.csv', [dict(method=m, **summary[m]) for m in METHODS])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'svg.fonttype': 'none', 'axes.titleweight': 'bold'})
    fig = plt.figure(figsize=(13.6, 9.3), facecolor='white')
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=.43)
    ax = fig.add_subplot(grid[0]); cov = fig.add_subplot(grid[1])
    shared_scores = {}
    for method in METHODS:
        values = np.asarray([curves[method][t] for t in shared]).mean(axis=0)
        shared_scores[method] = float(values[-1])
        ax.plot(np.arange(1,101), values, color=COLORS[method], linestyle=STYLES[method],
            linewidth=2.9 if method in LIVE_METHODS else 1.65,
            label=f'{LABELS[method]}  {values[-1]:.3f}', alpha=1 if method in LIVE_METHODS else .85)
    ax.set(xlim=(1,100), ylim=(0,1.02), xlabel='Evaluation attempts per task',
        ylabel='Mean best normalized score\nHigher is better', title=f'Fair 100-round comparison · same {len(shared)} completed tasks for every method')
    ax.set_xticks([1,10,20,40,60,80,100]); ax.grid(axis='y', alpha=.2)
    ax.legend(loc='lower right', ncol=3, fontsize=9.5, frameon=False,
              title=f'Score at evaluation 100 · matched {len(shared)}-task subset', title_fontsize=10)
    for method in LIVE_METHODS:
        values = [sum(len(curves[method][t])>=i for t in tasks) for i in range(1,101)]
        cov.step(np.arange(1,101), values, where='post', color=COLORS[method], linewidth=2.2,
                 label=f'{LABELS[method]}: {summary[method]["tasks_complete"]}/200 complete')
    cov.axhline(200, color='#777777', linestyle=':', linewidth=1.4,
                label='Six historical baselines: 200/200 complete')
    cov.set(xlim=(1,100), ylim=(0,213), xlabel='Evaluation attempt reached',
        ylabel='Tasks with recorded results', title='Coverage across the full 200-task split')
    cov.set_xticks([1,20,40,60,80,100]);cov.set_yticks([0,50,100,150,200]);cov.grid(axis='y',alpha=.2)
    cov.legend(loc='upper left', bbox_to_anchor=(0,-.38), ncol=2, fontsize=9, frameon=False)
    fig.suptitle('TaskSet convergence · updated live snapshot', fontsize=20, weight='bold', y=.975)
    fig.text(.5,.935,f'{started} China time  |  Seed 1  |  1,000 training steps per evaluation',ha='center',color='#555555')
    fig.text(.5,.025,'Interim matched subset; not a final 200-task ranking. Missing evaluations are never padded.\n'
             'Score = 1 − normalized validation loss; equal task weights. Eleven audited replacement draws are included.',
             ha='center',fontsize=9.5,color='#555555')
    fig.subplots_adjust(left=.10,right=.975,top=.85,bottom=.18)
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'convergence_taskset_updated.{ext}',dpi=190)
    plt.close(fig)

    # A second view uses exactly all 200 tasks, truncating each curve at the last
    # evaluation that every task in that method has actually reached.
    fig, ax = plt.subplots(figsize=(12.8,7.0))
    for method in METHODS:
        horizon=summary[method]['minimum_evaluations']
        if not horizon:
            continue
        values=np.asarray([curves[method][t][:horizon] for t in tasks]).mean(axis=0)
        label=LABELS[method]+(f' (through round {horizon})' if horizon<100 else '')
        ax.plot(np.arange(1,horizon+1),values,color=COLORS[method],linestyle=STYLES[method],
            linewidth=2.8 if method in LIVE_METHODS else 1.8,label=label,
            marker='o' if horizon==1 else None,markersize=7)
    ax.set(xlim=(1,100),ylim=(0,1.02),xlabel='Evaluation attempts per task',
        ylabel='Mean best normalized score · higher is better')
    ax.grid(axis='y',alpha=.2);ax.set_xticks([1,10,20,40,60,80,100])
    ax.legend(loc='lower right',ncol=2,frameon=False,fontsize=10)
    fig.suptitle('TaskSet convergence · all 200 held-out tasks',fontsize=19,weight='bold',y=.975)
    fig.text(.5,.92,'Fixed 200-task cohort · each curve stops at its fully observed common horizon',ha='center',color='#555555')
    fig.text(.5,.035,'SemanticOPT is omitted here until every task has a committed evaluation.\n'
             'BOLT has reached all tasks, but its full-cohort curve is limited by its least advanced task.',
             ha='center',fontsize=10,color='#555555')
    fig.subplots_adjust(left=.10,right=.97,top=.85,bottom=.16)
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'convergence_taskset_all200.{ext}',dpi=190)
    plt.close(fig)
    matched_recoveries=[x for x in recovery_tasks if x['task'] in shared]
    input_paths=[Path(__file__),PRIOR/'manifest.json',PRIOR/'per_task_curves.csv',PRIOR/'convergence.csv',
        CAMPAIGN/'assets/test200.json',CAMPAIGN/'assets/task_baselines.json',CAMPAIGN/'protocol.json',
        HISTORICAL/'split.json',HISTORICAL/'task_baselines.json',CAMPAIGN/'maintenance_revisions.json']
    metadata=dict(snapshot_started_at=started,
        generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        test_tasks=tasks,matched_completed_tasks=shared,matched_n=len(shared),
        matched_family_counts=dict(Counter(t.rsplit('_seed',1)[0] for t in shared)),
        methods=METHODS,progress=summary,matched_round100_scores=shared_scores,
        protocol=PROTOCOL,objective_metric=METRIC,seed=1,campaign_identity=signature,
        scoring='1 minus cumulative minimum normalized validation objective; equal task weights; no extra scaling or trimming',
        missing_policy='never padded; matched cohort requires 100 committed attempts for every method',
        aggregation='fixed matched completed tasks for the main plot; fixed 200 tasks at per-method common observed horizon for the companion plot',
        uncertainty='one seed; matched subset is completion-selected and not representative of the full split; no population confidence claim',
        failures=failures,failure_policy='consume attempt and retain previous incumbent; score zero before first success',
        audited_recovery_tasks=recovery_tasks,matched_recovery_tasks=matched_recoveries,
        recovery_caveat='11 original draws lost; user-authorized replacements are new stochastic measurements; flags retained in per-task CSV; extra physical execution disclosed',
        validation=dict(prior_aggregate_points_reproduced=600,test200_subset_of_old_test210=True,
            task_baseline_values_identical=True,train_test_disjoint=True,successful_objectives_recomputed=True,
            transactional_sqlite_reads=True,all_curves_monotone=True),
        sources=sources,input_sha256={str(p):sha(p) for p in input_paths})
    outputs=[p for p in OUT.iterdir() if p.suffix in ('.csv','.png','.pdf','.svg')]
    metadata['output_sha256']={p.name:sha(p) for p in outputs}
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    table='\n'.join(f'| {LABELS[m]} | {summary[m]["attempts"]:,}/20,000 | {summary[m]["tasks_complete"]}/200 | {shared_scores[m]:.4f} |' for m in METHODS)
    (OUT/'README.md').write_text(f'''# Updated TaskSet convergence

Snapshot started {started}; this is a read-only report and the campaigns continue running.

![Updated convergence](convergence_taskset_updated.png)

The main graph compares nine methods on the exact same **{len(shared)} tasks** with 100 committed attempts for every method. These tasks are a completion-selected subset of the current 200 held-out tasks; this is an interim comparison, not a final ranking of all 200 tasks. A separate coverage panel shows how many of the full 200 tasks have reached each evaluation round. No incomplete trajectory is extended or padded.

The companion `convergence_taskset_all200.png` uses exactly the full 200 tasks for each plotted method. Each line ends at that method's minimum observed round across those tasks. SemanticOPT has not reached every task, so it has no all-200 aggregate curve yet.

Both figures use the saved oracle score `1 - min_normalized_valid_outer`, best-so-far per task, averaged with equal task weights. Higher is better. This is validation-objective convergence on held-out task IDs, not separately measured final test loss. Failures/timeouts consume an attempt and preserve the incumbent; before any successful trial the score is zero. No extra minmax transformation or trimming is applied to plotted scores.

| Method | Evaluations | Complete tasks | Round-100 score on matched {len(shared)} tasks |
|---|---:|---:|---:|
{table}

Six historical baselines are taken from the previously audited per-task snapshot and restricted from 210 to the exact current 200 task IDs. All 600 prior aggregate points were reproduced. Baseline reference values match current ones for all 200 tasks; both historical and current training splits exclude these held-out task IDs. Live successful objectives were recomputed from their raw normalization inputs, and protocol/seed/task identities were checked. SQLite sources were read in per-ledger transactions; because the campaign remains live, there is no single global cross-campaign transaction.

Eleven user-authorized replacement measurements are included in current trajectories. The originals were lost to the earlier result-writer fault; replacements are new stochastic draws, and affected runs have an extra physical execution. Replacement-attempt and affected-trajectory flags are retained in `per_task_curves.csv`; `manifest.json` lists all affected tasks and their membership in the matched cohort. These facts must remain disclosed in final reporting.

The matched cohort spans {len(metadata['matched_family_counts'])} task families. Its exact task IDs, family distribution, snapshot timestamps, source paths, hashes, protocol checks and recovery provenance are in `manifest.json`. `convergence.csv`, `coverage.csv`, `progress.csv` and `per_task_curves.csv` retain the extracted data. PNG, PDF and SVG figures are available. One seed is used; no population confidence interval is claimed.

Reproduce with `/root/data/cys/baseline/envs/bl_taskset_lolbo/bin/python {Path(__file__).resolve()}`. A rerun takes a new live snapshot and can change the matched cohort.
''')
    print(json.dumps(dict(output=str(OUT),matched_tasks=len(shared),progress=summary,
        matched_round100_scores=shared_scores),indent=2),flush=True)


if __name__=='__main__':
    main()
