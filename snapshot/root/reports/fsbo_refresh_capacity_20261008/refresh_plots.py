"""Add completed FSBO minmax runs to the existing ML and TaskSet comparisons."""

from collections import defaultdict
import csv
from datetime import datetime
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata


ML_PRIOR = Path('/root/reports/ml_convergence_20261007_bolt')
TS_PRIOR = Path('/root/reports/taskset_convergence_20261003')
ML_NEW = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_fsbo_minmax_20261006')
TS_NEW = Path('/root/data/logs/taskset_fsbo_minmax_test210_20261006')
ML_OUT = Path('/root/reports/ml_convergence_20261008_fsbo')
TS_OUT = Path('/root/reports/taskset_convergence_20261008_fsbo')
NEW = 'fsbo_minmax'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previous = load('previous_ml_plot', ML_PRIOR / 'build_convergence.py')
base = load('ml_helpers', previous.BASE)
scorer = load('ml_scorer', previous.SCORER)


def read(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def draw_ml(curves, rank=False):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    main = 'avg_rank' if rank else 'mean_norm'
    methods = sorted(curves, key=lambda m: curves[m][main][-1], reverse=not rank)
    fig = plt.figure(figsize=(13.4, 9.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.4, wspace=.2)
    panels = [(fig.add_subplot(grid[0, :]), main, 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'avg_rank_cls' if rank else 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'avg_rank_rgs' if rank else 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            axis.step(np.arange(1, 101), curves[method][field], where='post',
                      color=base.COLORS[method], linewidth=2.9 if method == NEW else 2,
                      linestyle='--' if method == NEW else '-',
                      label=f'{base.LABELS[method]}: {curves[method][main][-1]:.4f}')
        axis.set(xlim=(1, 100), ylim=(len(methods)+.1, .9) if rank else (0, 1.02),
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        if rank:
            axis.set_yticks(range(1, len(methods)+1))
        axis.grid(axis='y', alpha=.22)
    panels[0][0].legend(loc='upper left' if rank else 'lower right', ncol=3,
                        frameon=False, fontsize=9, title='Final values at evaluation 100', title_fontsize=9)
    fig.suptitle('ML Test ' + ('Average Rank' if rank else 'Convergence') + ': Updated FSBO', fontsize=17, y=.975)
    subtitle = 'Raw best-so-far scores; ties share ranks' if rank else 'Pooled min-max scale after dropping worst 20%'
    fig.text(.5, .932, f'Seed 1 | {len(methods)} methods | {subtitle}', ha='center', fontsize=10, color='#555555')
    fig.text(.5, .018, 'Original FSBO retained for comparison. Timeouts consume attempts and preserve the incumbent.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    name = 'average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1'
    for extension in ('png', 'pdf'):
        fig.savefig(ML_OUT / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def ml():
    ML_OUT.mkdir(parents=True, exist_ok=True)
    prior = read(ML_PRIOR / 'audit.json')
    assert base.file_digest(base.REFERENCE) == prior['reference_script_sha256']
    perf, types = defaultdict(dict), {}
    for row in csv_rows(ML_PRIOR / 'normalized_task_curves.csv'):
        perf[row['method']].setdefault(row['task_id'], [None]*100)[int(row['trial'])-1] = float(row['measured_perf'])
        types[row['task_id']] = row['task_type']
    methods, keys = list(prior['methods']), sorted(types)
    cls = np.array([types[key] == 'cls' for key in keys])
    assert len(keys) == 132 and cls.sum() == 90 and set(perf) == set(methods)
    _, old_norm, old_ranks = scorer.score(perf, methods, keys, types)
    old_curves = previous.aggregate(old_norm, old_ranks, cls)
    for filename in ('convergence_by_trial.csv', 'average_rank_by_trial.csv'):
        for row in csv_rows(ML_PRIOR / filename):
            for field in row.keys() & old_curves[row['method']].keys():
                assert math.isclose(float(row[field]), old_curves[row['method']][field][int(row['trial'])-1], abs_tol=1e-10)
    print('ML: reproduced all prior nine-method score and rank curves.', flush=True)

    index, protocol = read(ML_NEW / 'task_index.json'), read(ML_NEW / 'protocol.json')
    assert protocol['seed'] == 1 and protocol['fsbo_target_scaling'] == 'minmax'
    assert base.file_digest(ML_NEW / 'tasks_132.json') == prior['manifest_sha256']
    assert {r['task_id'] for r in index['tasks']} == set(keys) and len(index['tasks']) == 132
    sources, perf[NEW] = [], {}
    for record in index['tasks']:
        assert record['method'] == 'fsbo' and record['status'] == 'complete'
        assert record['attempts'] == record['successful'] == 100 and record['failed'] == 0
        with scorer.ml_run_archive.open_text(record['trajectory'], newline='') as stream:
            text = stream.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        assert [int(r['iter_idx']) for r in rows] == list(range(100))
        task = record['task_id']
        values = np.asarray([float(row['perf']) for row in rows])
        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all() if types[task] == 'cls' else (values <= 0).all()
        assert np.allclose(np.maximum.accumulate(values), [float(r['best_so_far']) for r in rows], rtol=1e-12, atol=1e-12)
        for row in rows:
            assert int(row['trial_state']) == 0
            assert row['algorithm'] == task.split('/')[-1] == json.loads(row['config_json'])['algorithm']
            assert json.loads(row['assets_json'])['target_scaling'] == 'minmax'
        perf[NEW][task] = values.tolist()
        sources.append({**record, 'trajectory_text_sha256': base.digest(text.encode())})
    methods.append(NEW)
    _, norm, ranks = scorer.score(perf, methods, keys, types)
    curves = previous.aggregate(norm, ranks, cls)
    measured = np.asarray([[perf[m][key] for key in keys] for m in methods])
    best = np.maximum.accumulate(measured, axis=2)
    normalized = np.asarray([norm[m] for m in methods])
    ranked = np.asarray([ranks[m] for m in methods])
    assert measured.shape == (10, 132, 100) and not np.isnan(measured).any()
    assert np.isfinite(normalized).all() and ((normalized >= 0) & (normalized <= 1)).all()
    assert (np.diff(normalized, axis=2) >= -1e-12).all()
    assert np.allclose(ranked.sum(axis=0), len(methods)*(len(methods)+1)/2)
    differences = np.diff(np.sort(best, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    assert np.array_equal(ranked[:, separated], rankdata(-best, axis=0)[:, separated])
    base.LABELS.update(ckpt32_rgpe='ckpt32 (LLM+RGPE)', bolt_ml='BOLT (ML)', fsbo='FSBO (original)', fsbo_minmax='FSBO (minmax)')
    base.COLORS.update(ckpt32_rgpe='#009DB5', bolt_ml='#D03495', fsbo_minmax='#E26718')
    draw_ml(curves)
    draw_ml(curves, rank=True)

    pools, scales, task_rows, final, curve_rows, rank_rows = {}, [], [], [], [], []
    for k, key in enumerate(keys):
        pool = sorted(measured[:, k, :][np.isfinite(measured[:, k, :])].tolist())
        dropped = math.floor(.2*len(pool))
        pools[key] = pool
        scales.append({'task_id': key, 'pool_size': len(pool), 'n_dropped_for_scale': dropped,
                       'scale_min': pool[dropped], 'scale_max': pool[-1]})
        for m, method in enumerate(methods):
            for t in range(100):
                task_rows.append({'method': method, 'task_id': key, 'task_type': types[key], 'trial': t+1,
                                  'measured_perf': measured[m,k,t], 'best_so_far': best[m,k,t],
                                  'normalized_best_so_far': normalized[m,k,t], 'task_rank': ranked[m,k,t],
                                  'evaluation_status': 'SUCCESS' if math.isfinite(measured[m,k,t]) else 'TIMEOUT'})
    for m, method in enumerate(methods):
        final.append({'rank': 0, 'method': method, 'tasks': 132,
                      **{field: float(values[-1]) for field, values in curves[method].items()},
                      'classification_weight': 90/132, 'regression_weight': 42/132,
                      'attempts': 13200, 'successful_evaluations': int(np.isfinite(measured[m]).sum()),
                      'timeouts': int(np.isneginf(measured[m]).sum())})
        for t in range(100):
            curve_rows.append({'method': method, 'trial': t+1, 'classification_tasks': 90, 'regression_tasks': 42,
                               **{f: float(v[t]) for f,v in curves[method].items() if f.startswith('mean_')}})
            rank_rows.append({'method': method, 'trial': t+1, 'tasks': 132,
                              **{f: float(v[t]) for f,v in curves[method].items() if f.startswith('avg_rank')}})
    final.sort(key=lambda r: -r['mean_norm'])
    positions = scorer.reference.task_ranks({row['method']: -row['avg_rank'] for row in final})
    for i,row in enumerate(final, 1):
        row.update(rank=i, avg_rank_position=positions[row['method']])
    final_raw = {(key, method): float(best[m,k,-1]) for m,method in enumerate(methods) for k,key in enumerate(keys)}
    models = base.add_ml_model_scores(final, methods, keys, final_raw, pools, .2, scorer.reference)
    for name,rows in [('final_scores.csv', final), ('final_scores_by_ml_model.csv', models),
                      ('convergence_by_trial.csv', curve_rows), ('average_rank_by_trial.csv', rank_rows),
                      ('average_rank_final.csv', sorted(final, key=lambda r: r['avg_rank'])),
                      ('normalized_task_curves.csv', task_rows), ('normalization_scales.csv', scales)]:
        base.write_csv(ML_OUT / name, rows)
    save_json(ML_OUT / 'audit.json', {'generated_at': timestamp(), 'methods': methods, 'tasks':132,
        'seed':1, 'attempts':100, 'score_weighting':'task_proportion', 'classification_weight':90/132,
        'regression_weight':42/132, 'drop_worst_fraction':.2, 'scale_pool_methods':methods,
        'manifest_sha256':prior['manifest_sha256'], 'reference_script_sha256':prior['reference_script_sha256'],
        'fsbo_sources':sources, 'prior_all_curve_points_reproduced':True, 'independent_rank_check':True,
        'input_sha256':{str(p):base.file_digest(p) for p in [Path(__file__), ML_PRIOR/'audit.json',
            ML_PRIOR/'normalized_task_curves.csv', ML_NEW/'protocol.json', ML_NEW/'task_index.json']}})
    table = '\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.6f} |" for r in final)
    (ML_OUT/'README.md').write_text(f'''# ML Convergence With Updated FSBO

Generated {timestamp()}. All ten methods cover the same 132 tasks, seed 1, and
100 actual evaluation attempts. FSBO (minmax) is the completed new campaign;
FSBO (original) remains separately labelled for comparison.

Normalization remains pooled min-max after dropping the worst 20% of finite
measured scores, calculated per task over all methods and all 100 attempts.
Adding a method recalculates every normalized curve. Each task has equal weight:
90/132 classification and 42/132 regression. Average rank uses raw incumbents
and the benchmark's original tie handling. Timeouts retain the incumbent.

| Method | Mean normalized score | Average rank |
|---|---:|---:|
{table}

Validated 13,200 new FSBO observations, task membership, per-row minmax model
metadata, score direction, incumbent values, and all 100 prior score/rank points.
Independent rank checks and normalized-curve monotonicity checks passed.

The historical ckpt32 training-lineage qualification and differing historical
timeout budgets still apply. FSBO minmax used its saved 48-hour evaluation policy.
The incomplete RL-v14 and SemanticOpt campaigns are excluded.

PNG/PDF plots, per-round CSVs, per-model final scores, normalization scales and
source hashes are in this directory. Prior report: {ML_PRIOR}.
Reproduce with the openbox_qwen_eval environment: `python {Path(__file__)} ml`.
''')
    print('ML final scores:\n'+table, flush=True)


def taskset():
    TS_OUT.mkdir(parents=True, exist_ok=True)
    ts = load('taskset_plot_helpers', TS_PRIOR / 'plot_convergence.py')
    prior = read(TS_PRIOR / 'manifest.json')
    tasks = prior['test_tasks']
    split = read(TS_NEW / 'split.json')
    assert set(split['test']) == set(tasks) and len(tasks) == len(set(tasks)) == 210
    assert not set(tasks) & set(split['train'])
    assert ts.digest(TS_NEW/'task_baselines.json') == prior['baseline_sha256']
    baselines = read(TS_NEW/'task_baselines.json')['tasks']
    rows = csv_rows(TS_PRIOR/'per_task_curves.csv')
    matrices = {method: np.full((210,100), np.nan) for method in prior['methods']+[NEW]}
    ids = {task:i for i,task in enumerate(tasks)}
    for row in rows:
        matrices[row['method']][ids[row['task']],int(row['round'])-1] = float(row['best_normalized_loss'])
    for row in csv_rows(TS_PRIOR/'convergence.csv'):
        actual = matrices[row['method']][:,int(row['round'])-1].mean()
        assert math.isclose(actual, float(row['mean_best_normalized_loss']), abs_tol=1e-12)
    sources=[]
    for i,task in enumerate(tasks):
        result=read(TS_NEW/'results'/f'test.fsbo.{task}.json')
        curve, observations, failures = ts.load_run(TS_NEW, 'fsbo', task, result, baselines[task])
        assert not failures and result['n_successful'] == 100
        matrices[NEW][i] = curve
        for row in observations:
            row['method']=NEW
        rows.extend(observations)
        sources.append({'task':task, 'archive':result.get('archive'), 'finished_at':result.get('finished_at')})
        if (i+1)%50==0 or i==209:
            print(f'TaskSet: validated {i+1}/210 new FSBO histories.',flush=True)
    curves={method:values.mean(axis=0) for method,values in matrices.items()}
    assert all(np.isfinite(v).all() and (np.diff(v,axis=1)<=1e-12).all() for v in matrices.values())
    aggregate,final=[],[]
    for method,values in curves.items():
        for i,value in enumerate(values,1):
            aggregate.append({'cohort':'all_test210','method':method,'round':i,'n_tasks':210,
                              'mean_best_normalized_loss':value,'mean_best_normalized_score':1-value})
        final.append({'cohort':'all_test210','method':method,'n_tasks':210,
                      'round_100_mean_best_loss':values[-1], 'round_100_mean_best_score':1-values[-1],
                      'mean_loss_over_rounds_1_to_100':values.mean(),
                      'failed_evaluations':sum(r['method']==method and str(r['successful']).lower()=='false' for r in rows)})
    final.sort(key=lambda r:r['round_100_mean_best_loss'])
    ts.LABELS.update(fsbo='FSBO (original)',fsbo_minmax='FSBO (minmax)')
    ts.COLORS[NEW]='#E26718'
    ts.STYLES[NEW]='--'
    fig,axis=base.plt.subplots(figsize=(10.8,6.4))
    for row in final:
        method=row['method']
        axis.plot(np.arange(1,101),curves[method],color=ts.COLORS[method],linestyle=ts.STYLES[method],
                  linewidth=2.8 if method==NEW else 2.1,
                  label=f"{ts.LABELS[method]} ({row['round_100_mean_best_loss']:.4f})")
    axis.set(xlim=(1,100),ylim=(0,min(1,max(v.max() for v in curves.values())*1.13)),
             xlabel='Evaluations used (including failed attempts)',
             ylabel='Mean best normalized validation loss\nLower is better')
    axis.set_xticks([1,20,40,60,80,100])
    axis.grid(axis='y',alpha=.22)
    axis.legend(title='Method (loss at evaluation 100)',loc='upper right',frameon=False)
    fig.suptitle('TaskSet Test Convergence: Updated FSBO',fontsize=17,y=.975)
    fig.text(.5,.918,'All 210 test tasks | Seed 1 | 100 evaluations per task | Equal weight per task',
             ha='center',fontsize=11,color='#555555')
    fig.text(.5,.025,'Original FSBO retained for comparison. All six methods completed all 210 budgets.',
             ha='center',fontsize=10,color='#555555')
    fig.subplots_adjust(left=.11,right=.97,bottom=.16,top=.86)
    for extension in ('png','pdf'):
        fig.savefig(TS_OUT/f'convergence_taskset_test.{extension}',dpi=180)
    base.plt.close(fig)
    for name,data in [('convergence.csv',aggregate),('final_scores.csv',final),('per_task_curves.csv',rows)]:
        ts.write_csv(TS_OUT/name,data)
    save_json(TS_OUT/'manifest.json',{'generated_at':timestamp(),'methods':list(matrices),'test_tasks':tasks,
        'budget':100,'seed':1,'baseline_sha256':prior['baseline_sha256'],
        'normalization':prior['normalization'],'aggregation':prior['aggregation'],
        'new_fsbo_validated_evaluations':21000,'prior_all_curve_points_reproduced':True,'fsbo_sources':sources,
        'final_scores':final,'input_sha256':{str(p):ts.digest(p) for p in [Path(__file__),
            TS_PRIOR/'manifest.json',TS_PRIOR/'per_task_curves.csv',TS_NEW/'recipe.json',TS_NEW/'split.json']}})
    table='\n'.join(f"| {ts.LABELS[r['method']]} | {r['round_100_mean_best_loss']:.6f} | {r['round_100_mean_best_score']:.6f} |" for r in final)
    (TS_OUT/'README.md').write_text(f'''# TaskSet Convergence With Updated FSBO

Generated {timestamp()}. All six methods cover the same 210 completed test tasks,
seed 1, and 100 evaluations each. Original FSBO remains separately labelled.

The saved TaskSet oracle normalization and equal task weighting are unchanged.
The main plot shows mean best normalized validation loss (lower is better).
Scores in the CSV also report 1 - loss. No pooled ML normalization is applied.

| Method | Mean best loss | Mean best score |
|---|---:|---:|
{table}

All 21,000 new FSBO evaluations succeeded. Checked the shared test split,
training exclusion, baseline identity, evaluator protocol, raw-loss normalization,
and monotonic incumbents using the existing archive-aware history loader.
All 100 prior curve points were reproduced. This is validation-objective
convergence on held-out tasks, not separately recorded final TEST loss.

The new model uses minmax target scaling inside FSBO; the plot's oracle
normalization remains unchanged. Sources and hashes are in `manifest.json`.
Prior report: {TS_PRIOR}.
Reproduce with the openbox_qwen_eval environment: `python {Path(__file__)} taskset`.
''')
    print('TaskSet final scores:\n'+table,flush=True)


if __name__=='__main__':
    csv.field_size_limit(100_000_000)
    {'ml':ml,'taskset':taskset}[sys.argv[1]]()
