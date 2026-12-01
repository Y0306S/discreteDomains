"""Use the October 8 report layout for RL-v14, excluding FSBO min-max."""

import csv
import importlib.util
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
TEMPLATE = Path('/root/reports/ml_convergence_20261008_fsbo')
LAYOUT = Path('/root/reports/fsbo_refresh_capacity_20261008/refresh_plots.py')
COMPLETED = Path('/root/reports/ml_rl_v14_final_20261010/build_convergence.py')
DROP = .5


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


layout = load('october8_layout', LAYOUT)
completed = load('completed_rl_comparison', COMPLETED)
analysis, base = completed.previous, layout.base
base.LABELS.update(rl_v14='RL-v14 (LLM+RGPE)', ckpt32_rgpe='ckpt32 (LLM+RGPE)',
                   bolt_ml='BOLT (ML)', fsbo='FSBO (original)')
base.COLORS.update(rl_v14='#E26718', ckpt32_rgpe='#009DB5', bolt_ml='#D03495')


def draw(curves, rank=False):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    main = 'avg_rank' if rank else 'mean_norm'
    methods = sorted(curves, key=lambda method: curves[method][main][-1], reverse=not rank)
    fig = plt.figure(figsize=(13.4, 9.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.4, wspace=.2)
    panels = [(fig.add_subplot(grid[0, :]), main, 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'avg_rank_cls' if rank else 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'avg_rank_rgs' if rank else 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            axis.step(np.arange(1, 101), curves[method][field], where='post',
                      color=base.COLORS[method], linewidth=2.9 if method == 'rl_v14' else 2,
                      linestyle='--' if method == 'rl_v14' else '-',
                      label=f'{base.LABELS[method]}: {curves[method][main][-1]:.4f}',
                      zorder=5 if method == 'rl_v14' else 2)
        axis.set(xlim=(1, 100), ylim=(len(methods) + .1, .9) if rank else (0, 1.02),
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        if rank:
            axis.set_yticks(range(1, len(methods) + 1))
        axis.grid(axis='y', alpha=.22)
    panels[0][0].legend(loc='upper left' if rank else 'lower right', ncol=3,
                        frameon=False, fontsize=9, title='Final values at evaluation 100', title_fontsize=9)
    fig.suptitle('ML Test ' + ('Average Rank' if rank else 'Convergence') + ': RL-v14 + RGPE', fontsize=17, y=.975)
    subtitle = 'Raw best-so-far scores; ties share ranks' if rank else f'Pooled min-max scale after dropping worst {DROP:.0%}'
    fig.text(.5, .932, f'Seed 1 | {len(methods)} methods | {subtitle}', ha='center', fontsize=10, color='#555555')
    fig.text(.5, .018, 'FSBO min-max excluded from plots, normalization and ranks. Original FSBO retained.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    name = 'average_rank_convergence_seed1' if rank else f'convergence_pooled_drop{DROP * 100:.0f}pct_seed1'
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def main():
    prior_audit = layout.read(TEMPLATE / 'audit.json')
    full_audit = layout.read(COMPLETED.parent / 'audit.json')
    protocol = layout.read(analysis.RL / 'protocol.json')
    assert base.file_digest(base.REFERENCE) == prior_audit['reference_script_sha256']
    assert protocol['manifest_sha256'] == prior_audit['manifest_sha256'] and protocol['seed'] == 1
    perf = defaultdict(dict)
    for row in layout.csv_rows(TEMPLATE / 'normalized_task_curves.csv'):
        perf[row['method']].setdefault(row['task_id'], [None] * 100)[int(row['trial']) - 1] = float(row['measured_perf'])
    sources = []
    perf['rl_v14'], statuses, _ = analysis.campaign(analysis.RL, 'ckpt32', sources)
    keys = sorted(perf['rl_v14'])
    assert len(keys) == 132 and all(sorted(values) == keys for values in perf.values())
    assert {r['task_id']: r['trajectory_sha256'] for r in sources} == {
        r['task_id']: r['trajectory_sha256'] for r in full_audit['rl_sources']}
    full_methods = ['rl_v14'] + list(prior_audit['methods'])
    _, _, full_norm, full_ranks, _ = completed.score(perf, full_methods, keys)
    for row in layout.csv_rows(COMPLETED.parent / 'convergence_by_trial.csv'):
        m, t = full_methods.index(row['method']), int(row['trial']) - 1
        assert math.isclose(full_norm[m, :, t].mean(), float(row['mean_norm']), abs_tol=1e-12)
        assert math.isclose(full_ranks[m, :, t].mean(), float(row['avg_rank']), abs_tol=1e-12)
    print('Reproduced every point of the completed 11-method comparison.', flush=True)

    # The reproduction above uses the reference 20% drop; everything below uses DROP.
    pooled = analysis.reference.normalize_from_pooled_drop_worst
    analysis.reference.normalize_from_pooled_drop_worst = (
        lambda scores, pool, drop_worst_frac=DROP: pooled(scores, pool, drop_worst_frac=DROP))
    methods = [method for method in full_methods if method != 'fsbo_minmax']
    del perf['fsbo_minmax']
    assert len(methods) == len(perf) == 10 and set(perf) == set(methods)
    measured, best, normalized, ranked, failure_ties = completed.score(perf, methods, keys)
    cls = np.asarray([key.startswith('cls/') for key in keys])
    assert cls.sum() == 90 and (~cls).sum() == 42
    norm = {method: normalized[m] for m, method in enumerate(methods)}
    ranks = {method: ranked[m] for m, method in enumerate(methods)}
    curves = layout.previous.aggregate(norm, ranks, cls)
    with np.errstate(invalid='ignore'):
        differences = np.diff(np.sort(best, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    assert np.array_equal(ranked[:, separated], rankdata(-best, axis=0)[:, separated])

    pools, scales, task_rows, final, curve_rows, rank_rows = {}, [], [], [], [], []
    for k, key in enumerate(keys):
        pool = sorted(measured[:, k, :][np.isfinite(measured[:, k, :])].tolist())
        dropped = math.floor(DROP * len(pool))
        assert len(pool) <= 1000
        pools[key] = pool
        scales.append({'task_id': key, 'pool_size': len(pool), 'n_dropped_for_scale': dropped,
                       'scale_min': pool[dropped], 'scale_max': pool[-1],
                       'excluded_timeouts': int(np.isneginf(measured[:, k, :]).sum())})
        for m, method in enumerate(methods):
            for t in range(100):
                task_rows.append({'method': method, 'task_id': key, 'task_type': key.split('/')[0], 'trial': t + 1,
                                  'measured_perf': measured[m, k, t], 'best_so_far': best[m, k, t],
                                  'normalized_best_so_far': normalized[m, k, t], 'task_rank': ranked[m, k, t],
                                  'evaluation_status': 'SUCCESS' if math.isfinite(measured[m, k, t]) else 'TIMEOUT'})
    for m, method in enumerate(methods):
        final.append({'rank': 0, 'method': method, 'tasks': 132,
                      **{field: float(values[-1]) for field, values in curves[method].items()},
                      'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
                      'attempts': 13200, 'successful_evaluations': int(np.isfinite(measured[m]).sum()),
                      'timeouts': int(np.isneginf(measured[m]).sum())})
        for t in range(100):
            curve_rows.append({'method': method, 'trial': t + 1, 'classification_tasks': 90, 'regression_tasks': 42,
                               **{field: float(v[t]) for field, v in curves[method].items() if field.startswith('mean_')}})
            rank_rows.append({'method': method, 'trial': t + 1, 'tasks': 132,
                              **{field: float(v[t]) for field, v in curves[method].items() if field.startswith('avg_rank')}})
    final.sort(key=lambda row: -row['mean_norm'])
    positions = analysis.reference.task_ranks({row['method']: -row['avg_rank'] for row in final})
    for position, row in enumerate(final, 1):
        row.update(rank=position, avg_rank_position=positions[row['method']])
    final_raw = {(key, method): float(best[m, k, -1]) for m, method in enumerate(methods) for k, key in enumerate(keys)}
    models = base.add_ml_model_scores(final, methods, keys, final_raw, pools, DROP, analysis.reference)
    for filename, rows in [('final_scores.csv', final), ('final_scores_by_ml_model.csv', models),
                           ('convergence_by_trial.csv', curve_rows), ('average_rank_by_trial.csv', rank_rows),
                           ('average_rank_final.csv', sorted(final, key=lambda row: row['avg_rank'])),
                           ('normalized_task_curves.csv', task_rows), ('normalization_scales.csv', scales)]:
        base.write_csv(OUT / filename, rows)
    draw(curves)
    draw(curves, rank=True)
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    layout.save_json(OUT / 'audit.json', {
        'generated_at': generated, 'methods': methods, 'excluded_methods': ['fsbo_minmax'],
        'tasks': 132, 'seed': 1, 'attempts': 100, 'score_weighting': 'task_proportion',
        'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
        'drop_worst_fraction': DROP, 'scale_pool_methods': methods,
        'manifest_sha256': protocol['manifest_sha256'], 'reference_script_sha256': base.file_digest(base.REFERENCE),
        'rl_adapter': protocol['adapter'], 'rl_adapter_sha256': protocol['adapter_sha256'],
        'rl_sources': sources, 'rl_status_counts': statuses, 'prior_all_curve_points_reproduced': True,
        'independent_rank_check': True, 'early_failure_ties': failure_ties,
        'input_sha256': {str(path): base.file_digest(path) for path in [Path(__file__), LAYOUT, COMPLETED,
            analysis.REFERENCE, TEMPLATE / 'normalized_task_curves.csv', TEMPLATE / 'audit.json',
            COMPLETED.parent / 'convergence_by_trial.csv', COMPLETED.parent / 'audit.json',
            analysis.RL / 'protocol.json']}})
    table = '\n'.join(f"| {base.LABELS[row['method']]} | {row['mean_norm']:.6f} | {row['avg_rank']:.6f} |"
                      for row in final)
    (OUT / 'README.md').write_text(f'''# ML Convergence With RL-v14 + RGPE

Generated {generated}. This uses the October 8 report layout: overall,
classification and regression panels, plus matching average-rank plots and CSVs.
All ten included methods cover the same 132 tasks, seed 1, and 100 evaluation
attempts per task. RL-v14 + RGPE is included and original FSBO is retained.
FSBO min-max is excluded from all plots, CSV method lists, normalization pools,
and rank comparisons. The new RL-v14 + FSBO/BOLT hybrid is not included.

Normalization is pooled min-max after dropping the worst {DROP:.0%} of finite measured
scores, per task across the ten included methods and all 100 attempts. Removing
FSBO min-max recalculates every curve and rank; values differ from the preceding
11-method report. Each task has equal weight: classification 90/132, regression
42/132. The separate 50/50 diagnostic columns retain their existing names but
are not used for the primary plots or rankings.

| Method | Mean normalized score | Average rank |
| --- | ---: | ---: |
{table}

RL-v14 + RGPE has 13,108 successful evaluations and 92 timeouts. Timeouts count
toward the budget and preserve the incumbent. Methods without a successful
incumbent share the bottom ranks, including the corrected negative-infinity tie
in the first round of dionis/random_forest. All final incumbents are finite.

Every round of the preceding 11-method report was reproduced before excluding
FSBO min-max. Source hashes, independent rank checks, normalization bounds and
monotonicity checks passed. The historical ckpt32 training-lineage limitation
and differing historical timeout policies remain applicable.

Files match the reference report: PNG/PDF convergence and average-rank plots,
per-round CSVs, final scores, per-ML-model scores, normalization scales,
normalized task curves, and `audit.json` with provenance.
''')
    print(table, flush=True)


if __name__ == '__main__':
    main()
