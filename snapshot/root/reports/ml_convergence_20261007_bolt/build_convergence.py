#!/usr/bin/env python3
"""Extend the completed eight-method ML comparison with BOLT's 132 runs."""

import csv
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata


OUT = Path(__file__).resolve().parent
SCORER = Path('/root/reports/ml_bolt_comparison_20261007/score_bolt.py')
BASE = Path('/root/reports/ml_convergence_20261002_ckpt32_comparison/build_convergence.py')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aggregate(norm, ranks, cls):
    curves = {}
    for method, values in norm.items():
        c, r = values[cls].mean(axis=0), values[~cls].mean(axis=0)
        curves[method] = {
            'mean_norm': values.mean(axis=0),
            'mean_balanced_norm': values.mean(axis=0),
            'mean_cls_norm': c, 'mean_rgs_norm': r,
            'mean_type_balanced_norm': (c + r) / 2,
            'avg_rank': ranks[method].mean(axis=0),
            'avg_rank_cls': ranks[method][cls].mean(axis=0),
            'avg_rank_rgs': ranks[method][~cls].mean(axis=0),
            'avg_rank_balanced': (ranks[method][cls].mean(axis=0)
                                  + ranks[method][~cls].mean(axis=0)) / 2,
        }
        if not np.allclose(curves[method]['mean_norm'], (90 * c + 42 * r) / 132,
                           rtol=0, atol=1e-12):
            raise ValueError('Task weighting mismatch: ' + method)
    return curves


def draw(base, curves, timestamp, *, rank=False):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    field = 'avg_rank' if rank else 'mean_norm'
    methods = sorted(curves, key=lambda m: curves[m][field][-1], reverse=not rank)
    fig = plt.figure(figsize=(13.4, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.39, wspace=0.2)
    panels = [(fig.add_subplot(grid[0, :]), field, 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'avg_rank_cls' if rank else 'mean_cls_norm',
               'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'avg_rank_rgs' if rank else 'mean_rgs_norm',
               'Regression: 42 tasks')]
    for axis, key, title in panels:
        for method in methods:
            axis.step(np.arange(1, 101), curves[method][key], where='post',
                      color=base.COLORS[method], linewidth=2.8 if method == 'bolt_ml' else 2.1,
                      linestyle='--' if method == 'bolt_ml' else '-',
                      label=f"{base.LABELS[method]}: {curves[method][field][-1]:.4f}")
        axis.set(xlim=(1, 100), ylim=(9.1, 0.9) if rank else (0, 1.02),
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        if rank:
            axis.set_yticks(range(1, 10))
        axis.grid(axis='y', alpha=0.22)
    panels[0][0].legend(loc='upper left' if rank else 'lower right', ncol=3,
                        frameon=False, fontsize=9,
                        title='Final average rank at attempt 100' if rank else
                              'Final mean normalized score at attempt 100', title_fontsize=9)
    fig.suptitle('ML test split: ' + ('average rank' if rank else 'convergence')
                 + ' with BOLT', fontsize=17, y=0.975)
    subtitle = ('Raw best-so-far scores | Ties share ranks' if rank else
                'Pooled min-max scale after dropping worst 20% | Higher is better')
    fig.text(0.5, 0.932, 'Seed 1 | Nine methods | ' + subtitle,
             ha='center', fontsize=10, color='#555555')
    fig.text(0.5, 0.018, 'Timeouts count as attempts and preserve the incumbent. Generated '
             + timestamp + '.', ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.075, right=0.975)
    name = 'average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1'
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def main():
    base = load_module('plot_helpers', BASE)
    scorer = load_module('bolt_scores', SCORER)
    prior = scorer.PRIOR
    previous_audit = json.loads((prior / 'audit.json').read_text())
    reference_hash = base.file_digest(base.REFERENCE)
    if reference_hash != previous_audit['reference_script_sha256']:
        raise ValueError('Benchmark normalization/ranking code changed')
    perf, types = scorer.load_prior()
    methods = previous_audit['methods']
    keys = sorted(types)
    cls = np.array([types[key] == 'cls' for key in keys])
    if (set(perf) != set(methods) or len(methods) != 8 or len(keys) != 132
            or cls.sum() != 90 or any(set(perf[m]) != set(keys) for m in methods)):
        raise ValueError('Unexpected prior task or method coverage')

    _, old_norm, old_ranks = scorer.score(perf, methods, keys, types)
    old_curves = aggregate(old_norm, old_ranks, cls)
    for filename in ('convergence_by_trial.csv', 'average_rank_by_trial.csv'):
        with (prior / filename).open(newline='') as stream:
            for row in csv.DictReader(stream):
                for field in old_curves[row['method']].keys() & row.keys():
                    actual = old_curves[row['method']][field][int(row['trial']) - 1]
                    if not math.isclose(actual, float(row[field]), rel_tol=0, abs_tol=1e-10):
                        raise ValueError('Could not reproduce prior curve: ' + str(row))
    print('Reproduced all 100 points of the existing eight-method score/rank curves.', flush=True)

    index = json.loads((scorer.BOLT / 'task_index.json').read_text())
    protocol = json.loads((scorer.BOLT / 'protocol.json').read_text())
    if (len(index['tasks']) != 132 or len({r['task_id'] for r in index['tasks']}) != 132
            or index['manifest_sha256'] != previous_audit['manifest_sha256']
            or protocol['manifest_sha256'] != previous_audit['manifest_sha256']):
        raise ValueError('BOLT task manifest or record count mismatch')
    perf['bolt_ml'], statuses = scorer.load_bolt(keys)
    methods = methods + ['bolt_ml']
    _, norm, ranks = scorer.score(perf, methods, keys, types)
    curves = aggregate(norm, ranks, cls)
    measured = np.array([[perf[m][k] for k in keys] for m in methods])
    best = np.maximum.accumulate(measured, axis=2)
    if (measured.shape != (9, 132, 100) or np.isnan(measured).any()
            or np.isposinf(measured).any() or not np.isfinite(best[:, :, -1]).all()):
        raise ValueError('Missing or invalid evaluation scores')
    normalized = np.array([norm[m] for m in methods])
    ranked = np.array([ranks[m] for m in methods])
    if (not np.isfinite(normalized).all() or (normalized < 0).any()
            or (normalized > 1).any() or (np.diff(normalized, axis=2) < -1e-12).any()
            or not np.allclose(ranked.sum(axis=0), 45)):
        raise ValueError('Invalid normalized convergence or rank sums')
    differences = np.diff(np.sort(best, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    if not np.array_equal(ranked[:, separated], rankdata(-best, axis=0)[:, separated]):
        raise ValueError('Ranks disagree with independent SciPy calculation')

    scale_rows, task_rows, pools = [], [], {}
    for k, key in enumerate(keys):
        finite = measured[:, k, :][np.isfinite(measured[:, k, :])]
        pool = sorted(finite.tolist())
        pools[key] = pool
        dropped = math.floor(0.2 * len(pool))
        scale_rows.append({'task_id': key, 'pool_size': len(pool), 'n_dropped_for_scale': dropped,
                           'scale_min': pool[dropped], 'scale_max': pool[-1],
                           'excluded_timeouts': int(np.isneginf(measured[:, k, :]).sum())})
        for m, method in enumerate(methods):
            for t in range(100):
                task_rows.append({'method': method, 'task_id': key, 'task_type': types[key],
                                  'trial': t + 1, 'measured_perf': measured[m, k, t],
                                  'best_so_far': best[m, k, t],
                                  'normalized_best_so_far': normalized[m, k, t],
                                  'task_rank': ranked[m, k, t],
                                  'evaluation_status': 'SUCCESS' if np.isfinite(measured[m, k, t])
                                                       else 'TIMEOUT'})
    final_rows, curve_rows, rank_rows = [], [], []
    for m, method in enumerate(methods):
        final_rows.append({'rank': 0, 'method': method, 'tasks': 132,
                           **{field: float(values[-1]) for field, values in curves[method].items()},
                           'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
                           'attempts': 13200, 'successful_evaluations': int(np.isfinite(measured[m]).sum()),
                           'timeouts': int(np.isneginf(measured[m]).sum())})
        for t in range(100):
            curve_rows.append({'method': method, 'trial': t + 1, 'classification_tasks': 90,
                               'regression_tasks': 42,
                               **{field: float(values[t]) for field, values in curves[method].items()
                                  if field.startswith('mean_')}})
            rank_rows.append({'method': method, 'trial': t + 1, 'tasks': 132,
                              **{field: float(values[t]) for field, values in curves[method].items()
                                 if field.startswith('avg_rank')}})
    final_rows.sort(key=lambda row: -row['mean_norm'])
    positions = scorer.reference.task_ranks({row['method']: -row['avg_rank'] for row in final_rows})
    for position, row in enumerate(final_rows, 1):
        row['rank'], row['avg_rank_position'] = position, positions[row['method']]
    final_raw = {(key, method): float(best[m, k, -1])
                 for m, method in enumerate(methods) for k, key in enumerate(keys)}
    model_rows = base.add_ml_model_scores(final_rows, methods, keys, final_raw, pools, 0.2, scorer.reference)
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    base.LABELS.update(ckpt32_rgpe='ckpt32 (LLM+RGPE)', bolt_ml='BOLT (ML)')
    base.COLORS.update(ckpt32_rgpe='#009DB5', bolt_ml='#D03495')
    draw(base, curves, timestamp)
    draw(base, curves, timestamp, rank=True)
    for filename, rows in (
        ('final_scores.csv', final_rows), ('final_scores_by_ml_model.csv', model_rows),
        ('convergence_by_trial.csv', curve_rows), ('average_rank_by_trial.csv', rank_rows),
        ('average_rank_final.csv', sorted(final_rows, key=lambda row: row['avg_rank'])),
        ('normalized_task_curves.csv', task_rows), ('normalization_scales.csv', scale_rows),
    ):
        base.write_csv(OUT / filename, rows)

    sources = []
    for record in index['tasks']:
        with scorer.ml_run_archive.open_text(record['trajectory']) as stream:
            checksum = base.digest(stream.read().encode())
        sources.append({**record, 'trajectory_text_sha256': checksum})
    provenance = {'generated_at': timestamp, 'tasks': 132, 'task_types': {'cls': 90, 'rgs': 42},
                  'methods': methods, 'attempts': 100, 'seed': 1, 'score_weighting': 'task_proportion',
                  'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
                  'drop_worst_fraction': 0.2, 'scale_pool_methods': methods,
                  'reference_script_sha256': reference_hash,
                  'manifest_sha256': index['manifest_sha256'], 'bolt_sources': sources,
                  'bolt_status_counts': dict(statuses), 'prior_all_curve_points_reproduced': True,
                  'independent_rank_check': True,
                  'input_sha256': {str(path): base.file_digest(path) for path in
                                  [SCORER, BASE, Path(__file__), prior / 'normalized_task_curves.csv',
                                   prior / 'audit.json', prior / 'convergence_by_trial.csv',
                                   prior / 'average_rank_by_trial.csv', scorer.BOLT / 'task_index.json',
                                   scorer.BOLT / 'protocol.json']}}
    (OUT / 'audit.json').write_text(json.dumps(provenance, indent=2, allow_nan=False) + '\n')
    table = '\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.6f} |"
                      for r in final_rows)
    report = f"""# ML Convergence With BOLT

Generated {timestamp}. All nine methods cover the same 132 fixed test tasks,
seed 1, and 100 actual evaluation attempts per task: 90 classification and 42 regression.

## Calculation

The benchmark's pooled drop-worst-20% normalization is applied to raw best-so-far
scores. Its fixed per-task scale pools all finite measured results from the nine
methods over all 100 attempts. Adding BOLT recalculates every method's scale.
The main mean weights each task equally: classification 90/132, regression 42/132.
Average ranks use raw best-so-far scores, with the original 1e-12 tie tolerance.
Classification uses balanced accuracy; regression uses negative MSE.

BOLT has 13,179 successes and 21 timeouts across 132 completed budgets. Timeouts
count as attempts, preserve the incumbent, and do not enter the normalization pool.
Before the first success, normalized score is zero; no future result fills an earlier slot.

## Final Results

| Method | Mean Normalized Score | Average Rank |
| --- | ---: | ---: |
{table}

## Files And Verification

- `convergence_pooled_drop20pct_seed1.png` and PDF: overall, classification and regression.
- `average_rank_convergence_seed1.png` and PDF: corresponding average-rank curves.
- `final_scores.csv` and `final_scores_by_ml_model.csv`: overall and per-algorithm scores.
- Curve CSVs, normalization scales and `audit.json`: values and source provenance.
- Reproduced all 100 points of the previous eight-method score/rank curves before adding BOLT.
- Checked BOLT coverage, ordered attempts, status encoding and saved best-so-far values.
- Checked monotonic normalized curves, rank sums and independent SciPy ranks away from near-ties.

## Interpretation

BOLT is the ML adaptation: Qwen3.5-9B fine-tuned on ML train80, 10 learned starts
and 90 numeric ML LOLBO steps without a VAE. Earlier campaigns used different
evaluation timeout limits, so this compares attempt budgets, not equal elapsed
compute. The historical ckpt32 training-lineage qualification still applies.
FSBO here is the completed original campaign; the new minmax rerun is incomplete.
The active RL-v14 and SemanticOpt campaigns are not included in this complete-task comparison.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /root/blockdata/miniconda3/envs/openbox_qwen_eval/bin/python {OUT / 'build_convergence.py'}
```
"""
    (OUT / 'README.md').write_text(report)
    print(table, flush=True)
    print('Saved plots and CSVs to ' + str(OUT), flush=True)


if __name__ == '__main__':
    main()
