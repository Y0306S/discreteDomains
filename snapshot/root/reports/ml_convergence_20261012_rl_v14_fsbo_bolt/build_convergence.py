"""Add the completed RL-v14/FSBO/BOLT recipe to the verified ML comparison."""

import csv
import importlib.util
import io
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/ml_convergence_20261011_semanticopt')
FSBO_REPORT = Path('/root/reports/ml_convergence_20261008_fsbo')
HYBRID = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_fsbo_minmax_20261009')
NEW = 'rl_v14_fsbo_bolt_warm'
csv.field_size_limit(2**30)

spec = importlib.util.spec_from_file_location('semanticopt_plot', PRIOR / 'build_convergence.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
previous, base, analysis = source.previous, source.base, source.analysis
archive = analysis.archive
base.LABELS.update({NEW: 'RL-v14 + FSBO minmax + BOLT WS', 'fsbo_minmax': 'FSBO (minmax)'})
base.COLORS.update({NEW: '#C32735', 'fsbo_minmax': '#8B6846'})


def read_curves(path, selected=None):
    perf, statuses = defaultdict(dict), defaultdict(dict)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            method, key, trial = row['method'], row['task_id'], int(row['trial']) - 1
            if selected is not None and method not in selected:
                continue
            values = perf[method].setdefault(key, [None] * 100)
            assert values[trial] is None, (method, key, trial)
            values[trial] = float(row['measured_perf'])
            statuses[method].setdefault(key, [None] * 100)[trial] = row['evaluation_status']
    return perf, statuses


def aggregate(normalized, ranked, methods, keys):
    cls = np.array([key.startswith('cls/') for key in keys])
    assert cls.sum() == 90 and (~cls).sum() == 42
    return previous.layout.previous.aggregate(
        {m: normalized[i] for i, m in enumerate(methods)},
        {m: ranked[i] for i, m in enumerate(methods)}, cls)


def draw(curves, destination, rank=False, rounds=100):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    main = 'avg_rank' if rank else 'mean_norm'
    methods = sorted(curves, key=lambda m: curves[m][main][rounds - 1], reverse=not rank)
    fig = plt.figure(figsize=(14.2, 10.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=.43, wspace=.21)
    panels = [(fig.add_subplot(grid[0, :]), main, 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'avg_rank_cls' if rank else 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'avg_rank_rgs' if rank else 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            style = '--' if method == 'rl_v14' else '-.' if method in ('semanticopt', 'fsbo_minmax') else '-'
            axis.step(range(1, rounds + 1), curves[method][field][:rounds], where='post',
                      color=base.COLORS[method], linewidth=3.1 if method == NEW else 1.8,
                      linestyle=style, label=f'{base.LABELS[method]}: {curves[method][main][rounds - 1]:.4f}',
                      zorder=6 if method == NEW else 2)
        axis.set(xlim=(1, rounds), ylim=(len(methods) + .1, .9) if rank else (0, 1.02),
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([v for v in [1, 10, 20, 40, 60, 80, 100] if v <= rounds])
        if rank:
            axis.set_yticks(range(1, len(methods) + 1))
        axis.grid(axis='y', alpha=.22)
    fig.legend(*panels[0][0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .046),
               ncol=3, frameon=False, fontsize=9, title=f'Values at evaluation {rounds}', title_fontsize=10)
    fig.suptitle('ML Test ' + ('Average Rank' if rank else 'Convergence') + ': Completed RL-v14 Hybrid',
                 fontsize=17, y=.976)
    subtitle = 'Raw best-so-far scores; ties share ranks' if rank else 'Pooled min-max after dropping the worst 20%'
    fig.text(.5, .94, f'Seed 1 | {len(methods)} completed methods | {subtitle}', ha='center', fontsize=10, color='#555555')
    footer = 'Standalone FSBO minmax included.' if 'fsbo_minmax' in methods else 'Standalone FSBO minmax excluded; original FSBO retained.'
    fig.text(.5, .018, footer + ' Timeouts consume attempts and preserve the incumbent.', ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.875, bottom=.255, left=.075, right=.975)
    name = 'average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1'
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def load_hybrid(expected_keys, manifest_hash):
    protocol = archive.load_json(HYBRID / 'protocol.json')
    parent = archive.load_json(analysis.RL / 'protocol.json')
    assert protocol['manifest_sha256'] == parent['manifest_sha256'] == manifest_hash
    assert base.file_digest(HYBRID / 'tasks_132.json') == manifest_hash
    assert protocol['seed'] == parent['seed'] == 1 and protocol['methods'] == ['ckpt32']
    assert protocol['adapter_sha256'] == parent['adapter_sha256']
    assert base.file_digest(Path(protocol['adapter']) / 'adapter_model.safetensors') == protocol['adapter_sha256']
    assert protocol['fsbo_target_scaling'] == 'minmax' and protocol['warm_start_source'] == 'bolt_first3'
    assert base.file_digest(HYBRID / 'warm_start_presets.json') == protocol['warm_start_sha256']
    presets = archive.load_json(HYBRID / 'warm_start_presets.json')
    index = archive.load_json(HYBRID / 'task_index.json')['tasks']
    assert len(index) == 132 and sorted(r['task_id'] for r in index) == expected_keys
    perf, statuses, sources = {}, {}, []
    counts = Counter()
    for record in index:
        key = record['task_id']
        progress = archive.load_json(HYBRID / 'sessions/ckpt32' / key / 'progress.json')
        assert progress['budget_exhausted'] and progress['attempts'] == 100 and not progress['pending']
        assert record['method'] == 'ckpt32' and record.get('seed', 1) == 1
        path = Path(progress['trajectory'])
        assert path.is_relative_to(HYBRID)
        with archive.open_text(path, newline='') as stream:
            text = stream.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        assert [int(r['iter_idx']) for r in rows] == list(range(100)), key
        values = np.array([float(r['perf']) for r in rows])
        states = [r['evaluation_status'] for r in rows]
        assert set(states) <= {'SUCCESS', 'TIMEOUT', 'FAILED', 'ERROR'}
        successful = np.array([s == 'SUCCESS' for s in states])
        assert np.isfinite(values[successful]).all() and np.isneginf(values[~successful]).all()
        assert successful.sum() == progress['successful'] and (~successful).sum() == progress['failed']
        assert ((values[successful] >= 0) & (values[successful] <= 1)).all() if key.startswith('cls/') else (values[successful] <= 0).all()
        assert np.allclose(np.maximum.accumulate(values), [float(r['best_so_far']) for r in rows], rtol=1e-12, atol=1e-12)
        config = archive.load_json(path.parent / 'config.json')
        params = config['optimizer_params']
        dataset, algorithm = key.split('/')[1:]
        assert config['seed'] == 1 and config['optimizer'] == 'ptllm_fsbo' and config['include_algorithms'] == [algorithm]
        assert config['metric'] == ('bal_acc' if key.startswith('cls/') else 'mse')
        assert params['response_format'] == 'rationale_json' and params['bo_arm'] == 'fsbo'
        assert params['adapter_verification']['sha256'] == protocol['adapter_sha256']
        assert params['adapter_verification']['verified_tensors'] == 496
        for i, row in enumerate(rows):
            actual = json.loads(row['config_json'])
            assert actual['algorithm'] == row['algorithm'] == algorithm
            assert float(row['evaluation_limit_seconds']) == 2400
            assert row['warm_start_source'] == 'bolt_first3'
            assert json.loads(row['fsbo_assets_json'])['target_scaling'] == 'minmax'
            if i < 3:
                assert row['configuration_source'] == 'bolt_warm_start'
                assert actual == presets[dataset + ':' + algorithm][i]
        perf[key], statuses[key] = values, states
        counts.update(states)
        sources.append({'task_id': key, 'trajectory': str(path), 'trajectory_sha256': analysis.digest(text.encode()),
                        'attempts': 100, 'successful': progress['successful'], 'failed': progress['failed']})
    print(f'Verified all 132 hybrid trajectories: {dict(counts)}', flush=True)
    return perf, statuses, sources, protocol


def build(perf, statuses, methods, keys, destination, provenance):
    measured, best, normalized, ranked, failure_ties = previous.completed.score(perf, methods, keys)
    assert measured.shape == (len(methods), 132, 100)
    curves = aggregate(normalized, ranked, methods, keys)
    with np.errstate(invalid='ignore'):
        differences = np.diff(np.sort(best, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    assert np.array_equal(ranked[:, separated], rankdata(-best, axis=0)[:, separated])
    pools, scales, task_rows, final, curve_rows, rank_rows = {}, [], [], [], [], []
    for k, key in enumerate(keys):
        pool = sorted(measured[:, k][np.isfinite(measured[:, k])].tolist())
        dropped = math.floor(.2 * len(pool))
        pools[key] = pool
        scales.append({'task_id': key, 'pool_size': len(pool), 'n_dropped_for_scale': dropped,
                       'scale_min': pool[dropped], 'scale_max': pool[-1]})
        if pool[-1] > pool[dropped]:
            direct = np.clip((best[:, k] - pool[dropped]) / (pool[-1] - pool[dropped]), 0, 1)
            assert np.allclose(normalized[:, k], direct, atol=1e-12)
        for i, method in enumerate(methods):
            for t in range(100):
                task_rows.append({'method': method, 'task_id': key, 'task_type': key.split('/')[0], 'trial': t + 1,
                    'measured_perf': measured[i, k, t], 'best_so_far': best[i, k, t],
                    'normalized_best_so_far': normalized[i, k, t], 'task_rank': ranked[i, k, t],
                    'evaluation_status': statuses[method][key][t]})
    for i, method in enumerate(methods):
        status_count = Counter(s for states in statuses[method].values() for s in states)
        final.append({'rank': 0, 'method': method, 'tasks': 132,
                      **{field: float(v[-1]) for field, v in curves[method].items()},
                      'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
                      'attempts': 13200, 'successful_evaluations': status_count['SUCCESS'],
                      'timeouts': status_count['TIMEOUT'], 'failed_evaluations': status_count['FAILED'] + status_count['ERROR']})
        for t in range(100):
            curve_rows.append({'method': method, 'trial': t + 1, 'classification_tasks': 90, 'regression_tasks': 42,
                               **{f: float(v[t]) for f, v in curves[method].items() if f.startswith('mean_')}})
            rank_rows.append({'method': method, 'trial': t + 1, 'tasks': 132,
                              **{f: float(v[t]) for f, v in curves[method].items() if f.startswith('avg_rank')}})
    final.sort(key=lambda r: -r['mean_norm'])
    rank_positions = analysis.reference.task_ranks({r['method']: -r['avg_rank'] for r in final})
    for position, row in enumerate(final, 1):
        row.update(rank=position, avg_rank_position=rank_positions[row['method']])
    final_raw = {(key, m): float(best[i, k, -1]) for i, m in enumerate(methods) for k, key in enumerate(keys)}
    models = base.add_ml_model_scores(final, methods, keys, final_raw, pools, .2, analysis.reference)
    paired = []
    new = methods.index(NEW)
    for i, method in enumerate(methods):
        if method == NEW:
            continue
        for trial in (3, 8, 20, 40, 80, 100):
            d = best[new, :, trial - 1] - best[i, :, trial - 1]
            paired.append({'other_method': method, 'round': trial, 'tasks': 132,
                'hybrid_wins': int((d > 1e-12).sum()), 'ties': int((np.abs(d) <= 1e-12).sum()),
                'hybrid_losses': int((d < -1e-12).sum()),
                'hybrid_mean_norm': float(normalized[new, :, trial - 1].mean()),
                'other_mean_norm': float(normalized[i, :, trial - 1].mean()),
                'mean_normalized_difference': float((normalized[new, :, trial - 1] - normalized[i, :, trial - 1]).mean())})
    destination.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('final_scores.csv', final), ('final_scores_by_ml_model.csv', models),
                           ('convergence_by_trial.csv', curve_rows), ('average_rank_by_trial.csv', rank_rows),
                           ('average_rank_final.csv', sorted(final, key=lambda r: r['avg_rank'])),
                           ('normalized_task_curves.csv', task_rows), ('normalization_scales.csv', scales),
                           ('hybrid_head_to_head.csv', paired)]:
        base.write_csv(destination / filename, rows)
    draw(curves, destination)
    draw(curves, destination, rank=True)
    draw(curves, destination / 'round80', rounds=80)
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    previous.layout.save_json(destination / 'audit.json', dict(provenance, generated_at=generated, methods=methods,
        tasks=132, seed=1, attempts=100, drop_worst_fraction=.2, normalization_pool_rounds=100,
        score_weighting='task_proportion', classification_weight=90 / 132, regression_weight=42 / 132,
        standalone_fsbo_minmax_included='fsbo_minmax' in methods, independent_minmax_check=True,
        independent_rank_check=True, early_failure_ties=failure_ties))
    table = '\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.6f} |" for r in final)
    (destination / 'README.md').write_text(f'''# Completed RL-v14 Hybrid Convergence

Generated {generated}. All {len(methods)} methods cover the same 132 tasks, seed 1,
and 100 actual evaluation attempts. The new method is RL-v14 + FSBO minmax + BOLT
warm starts: the first three chronological BOLT predictions, evaluated afresh.
All 13,200 hybrid attempts were verified: 13,188 successes and 12 timeouts.

Normalization pools finite measured scores across all included methods and all
100 attempts for each task, drops the worst floor(20% * pool size), and applies
min-max scaling to the incumbent, clipped to [0,1]. Each task has equal weight:
90/132 classification and 42/132 regression. Timeouts consume one attempt and
retain the incumbent; they do not set the normalization scale. Ranks use raw
incumbents with averaged ties, including tied failed initial incumbents.
Adding methods changes every scale and rank; compare scores within this report.

| Method | Mean normalized score | Average rank |
| --- | ---: | ---: |
{table}

Standalone FSBO minmax is {'included' if 'fsbo_minmax' in methods else 'excluded'}.
BORA is still incomplete; OptFormer, ORPO evaluation and ToSFiT have not started.
These methods are not included in the completed 132-task comparison.
The top-level report contains all 13 completed methods. The sibling
`without_standalone_fsbo_minmax/` version preserves the earlier 12-method selection.
The `round80/` view truncates these curves while retaining their 100-round scales.

Both warm starts and the BO arm differ from RL-v14 + RGPE, so the comparison
does not isolate either change. This is a descriptive single-seed result.
Historical ckpt32 results retain the documented training-lineage limitation;
historical timeout policies also differ. SemanticOpt uses the corrected rerun.

The prior 11-method curves and ranks were reproduced before adding new data.
Hybrid trajectories passed task/seed/budget/status/incumbent checks; saved model
verification, FSBO minmax metadata and the three BOLT presets were checked.
Independent min-max and rank checks passed. `final_scores.csv` includes per-model
columns; dedicated per-model, per-task and per-round CSVs and head-to-head counts
are also provided. `audit.json` records source paths and input checksums.
''')
    print(str(destination), flush=True)
    print(table, flush=True)


def main():
    prior_audit = archive.load_json(PRIOR / 'audit.json')
    assert base.file_digest(base.REFERENCE) == prior_audit['reference_script_sha256']
    perf, statuses = read_curves(PRIOR / 'normalized_task_curves.csv')
    old_methods = list(prior_audit['methods'])
    keys = sorted(perf[old_methods[0]])
    assert len(old_methods) == 11 and len(keys) == 132
    assert all(sorted(perf[m]) == keys for m in old_methods)
    _, _, old_norm, old_rank, _ = previous.completed.score(perf, old_methods, keys)
    old_curves = aggregate(old_norm, old_rank, old_methods, keys)
    for filename in ('convergence_by_trial.csv', 'average_rank_by_trial.csv'):
        for row in previous.layout.csv_rows(PRIOR / filename):
            for field in row.keys() & old_curves[row['method']].keys():
                assert math.isclose(float(row[field]), old_curves[row['method']][field][int(row['trial']) - 1], abs_tol=1e-12)
    print('Reproduced every prior score and rank curve point.', flush=True)
    perf[NEW], statuses[NEW], sources, protocol = load_hybrid(keys, prior_audit['manifest_sha256'])
    fsbo_perf, fsbo_status = read_curves(FSBO_REPORT / 'normalized_task_curves.csv')
    assert archive.load_json(FSBO_REPORT / 'audit.json')['manifest_sha256'] == prior_audit['manifest_sha256']
    for method in set(fsbo_perf) & set(old_methods):
        for key in keys:
            assert np.array_equal(perf[method][key], fsbo_perf[method][key])
    perf['fsbo_minmax'], statuses['fsbo_minmax'] = fsbo_perf['fsbo_minmax'], fsbo_status['fsbo_minmax']
    assert sorted(perf['fsbo_minmax']) == keys
    assert all(s == 'SUCCESS' for values in statuses['fsbo_minmax'].values() for s in values)
    inputs = [Path(__file__), PRIOR / 'build_convergence.py', PRIOR / 'normalized_task_curves.csv',
              PRIOR / 'audit.json', FSBO_REPORT / 'normalized_task_curves.csv', FSBO_REPORT / 'audit.json',
              HYBRID / 'protocol.json', HYBRID / 'warm_start_presets.json', HYBRID / 'warm_start_provenance.json']
    provenance = {'manifest_sha256': protocol['manifest_sha256'],
                  'reference_script_sha256': base.file_digest(base.REFERENCE),
                  'prior_all_curve_points_reproduced': True, 'hybrid_sources': sources,
                  'hybrid_status_counts': dict(Counter(s for values in statuses[NEW].values() for s in values)),
                  'adapter': protocol['adapter'], 'adapter_sha256': protocol['adapter_sha256'],
                  'input_sha256': {str(p): base.file_digest(p) for p in inputs}}
    build(perf, statuses, old_methods + [NEW, 'fsbo_minmax'], keys, OUT, provenance)
    build(perf, statuses, old_methods + [NEW], keys, OUT / 'without_standalone_fsbo_minmax', provenance)


if __name__ == '__main__':
    main()
