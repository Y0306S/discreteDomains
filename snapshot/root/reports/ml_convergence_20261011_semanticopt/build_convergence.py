"""Add the corrected, completed SemanticOpt campaign to the 132-task comparison."""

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
PRIOR = Path('/root/reports/ml_convergence_20261010_rl_v14_no_fsbo_minmax')
SEM = Path('/root/data/cys/baseline/campaigns/ml_semanticopt_132_20261005')
NEW = 'semanticopt'
spec = importlib.util.spec_from_file_location('previous_plot', PRIOR / 'build_convergence.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
analysis, base = previous.analysis, previous.base
archive = analysis.archive
base.LABELS[NEW] = 'SemanticOpt (ML)'
base.COLORS[NEW] = '#202020'


def draw(curves, rank=False, rounds=100):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    main = 'avg_rank' if rank else 'mean_norm'
    methods = sorted(curves, key=lambda m: curves[m][main][rounds - 1], reverse=not rank)
    fig = plt.figure(figsize=(13.4, 9.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.4, wspace=.2)
    panels = [(fig.add_subplot(grid[0, :]), main, 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'avg_rank_cls' if rank else 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'avg_rank_rgs' if rank else 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            axis.step(range(1, rounds + 1), curves[method][field][:rounds], where='post',
                      color=base.COLORS[method], linewidth=3 if method == NEW else 1.9,
                      linestyle='-.' if method == NEW else '--' if method == 'rl_v14' else '-',
                      label=f'{base.LABELS[method]}: {curves[method][main][rounds - 1]:.4f}',
                      zorder=6 if method == NEW else 2)
        axis.set(xlim=(1, rounds), ylim=(len(methods) + .1, .9) if rank else (0, 1.02),
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([v for v in [1, 10, 20, 40, 60, 80, 100] if v <= rounds])
        if rank:
            axis.set_yticks(range(1, len(methods) + 1))
        axis.grid(axis='y', alpha=.22)
    panels[0][0].legend(loc='upper left' if rank else 'lower right', ncol=3,
                        frameon=False, fontsize=9, title=f'Values at evaluation {rounds}', title_fontsize=9)
    fig.suptitle('ML Test ' + ('Average Rank' if rank else 'Convergence') + ': SemanticOpt Added', fontsize=17, y=.975)
    subtitle = 'Raw best-so-far scores; ties share ranks' if rank else 'Pooled min-max after dropping worst 20%'
    fig.text(.5, .932, f'Seed 1 | {len(methods)} methods | {subtitle}', ha='center', fontsize=10, color='#555555')
    fig.text(.5, .018, 'Standalone FSBO minmax and the incomplete RL-v14/FSBO/BOLT hybrid excluded. Original FSBO retained.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    name = 'average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1'
    destination = OUT if rounds == 100 else OUT / 'round80_all132'
    destination.mkdir(exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def main():
    prior_audit = previous.layout.read(PRIOR / 'audit.json')
    protocol = previous.layout.read(SEM / 'protocol.json')
    assert base.file_digest(base.REFERENCE) == prior_audit['reference_script_sha256']
    assert base.file_digest(SEM / 'tasks_132.json') == protocol['manifest_sha256'] == prior_audit['manifest_sha256']
    assert protocol['seed'] == 1 and protocol['methods'] == [NEW]
    assert base.file_digest(Path(protocol['adapter']) / 'adapter_model.safetensors') == protocol['adapter_sha256']
    perf, status_by_task = defaultdict(dict), defaultdict(dict)
    for row in previous.layout.csv_rows(PRIOR / 'normalized_task_curves.csv'):
        method, key, t = row['method'], row['task_id'], int(row['trial']) - 1
        perf[method].setdefault(key, [None] * 100)[t] = float(row['measured_perf'])
        status_by_task[method].setdefault(key, [None] * 100)[t] = row['evaluation_status']
    methods = list(prior_audit['methods'])
    keys = sorted(perf[methods[0]])
    assert len(keys) == 132 and all(sorted(perf[m]) == keys for m in methods)
    _, _, old_norm, old_ranks, _ = previous.completed.score(perf, methods, keys)
    old_curves = previous.layout.previous.aggregate(
        {m: old_norm[i] for i, m in enumerate(methods)},
        {m: old_ranks[i] for i, m in enumerate(methods)}, np.array([k.startswith('cls/') for k in keys]))
    for filename in ('convergence_by_trial.csv', 'average_rank_by_trial.csv'):
        for row in previous.layout.csv_rows(PRIOR / filename):
            for field in row.keys() & old_curves[row['method']].keys():
                assert math.isclose(float(row[field]), old_curves[row['method']][field][int(row['trial']) - 1], abs_tol=1e-12)
    print('Reproduced all previous convergence and rank points.', flush=True)

    sources = []
    perf[NEW], statuses, _ = analysis.campaign(SEM, NEW, sources)
    assert sorted(perf[NEW]) == keys and sum(statuses.values()) == 13200
    notes = Counter()
    first_timestamps = []
    for record in sources:
        trajectory = Path(record['trajectory'])
        assert trajectory.is_relative_to(SEM) and 'superseded' not in str(trajectory)
        progress = archive.load_json(SEM / 'sessions' / NEW / record['task_id'] / 'progress.json')
        assert not progress['pending'] and progress['successful'] + progress['failed'] == 100
        config = archive.load_json(trajectory.parent / 'config.json')
        dataset, algorithm = record['task_id'].split('/')[1:]
        assert config['optimizer'] == NEW and config['seed'] == 1
        assert config['task_id'] == f'{dataset}_{algorithm}_{NEW}' and config['include_algorithms'] == [algorithm]
        assert config['metric'] == ('bal_acc' if record['task_id'].startswith('cls/') else 'mse')
        with archive.open_text(trajectory, newline='') as stream:
            text = stream.read()
        assert analysis.digest(text.encode()) == record['trajectory_sha256']
        rows = list(csv.DictReader(io.StringIO(text)))
        first_timestamps.append(rows[0]['ts'])
        for row in rows:
            assert row['oracle_called'] == 'True' and float(row['evaluation_limit_seconds']) == 2400
            assets = json.loads(row['assets_json'])
            assert assets['adapter_sha256'] == protocol['adapter_sha256'] and assets['base_model'] == protocol['base_model']
            assert assets['candidate_batch_size'] == 2 and assets['initialization_count'] == 5
            assert json.loads(row['config_json'])['algorithm'] == algorithm
            notes[row['note']] += 1
        status_by_task[NEW][record['task_id']] = [row['evaluation_status'] for row in rows]
    assert min(first_timestamps) >= '2026-10-08', 'Unexpected pre-rerun result'
    print(f'Verified all 132 corrected SemanticOpt trajectories: {statuses}', flush=True)

    methods.append(NEW)
    measured, best, normalized, ranked, failure_ties = previous.completed.score(perf, methods, keys)
    cls = np.array([key.startswith('cls/') for key in keys])
    curves = previous.layout.previous.aggregate(
        {m: normalized[i] for i, m in enumerate(methods)}, {m: ranked[i] for i, m in enumerate(methods)}, cls)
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
                    'evaluation_status': status_by_task[method][key][t]})
    for i, method in enumerate(methods):
        status_count = Counter(s for values in status_by_task[method].values() for s in values)
        final.append({'rank': 0, 'method': method, 'tasks': 132,
                      **{field: float(values[-1]) for field, values in curves[method].items()},
                      'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
                      'attempts': 13200, 'successful_evaluations': status_count['SUCCESS'],
                      'timeouts': status_count['TIMEOUT'], 'failed_evaluations': status_count['FAILED'] + status_count['ERROR']})
        for t in range(100):
            curve_rows.append({'method': method, 'trial': t + 1, 'classification_tasks': 90, 'regression_tasks': 42,
                               **{field: float(v[t]) for field, v in curves[method].items() if field.startswith('mean_')}})
            rank_rows.append({'method': method, 'trial': t + 1, 'tasks': 132,
                              **{field: float(v[t]) for field, v in curves[method].items() if field.startswith('avg_rank')}})
    final.sort(key=lambda r: -r['mean_norm'])
    positions = analysis.reference.task_ranks({r['method']: -r['avg_rank'] for r in final})
    for position, row in enumerate(final, 1):
        row.update(rank=position, avg_rank_position=positions[row['method']])
    final_raw = {(key, m): float(best[i, k, -1]) for i, m in enumerate(methods) for k, key in enumerate(keys)}
    models = base.add_ml_model_scores(final, methods, keys, final_raw, pools, .2, analysis.reference)
    paired = []
    sem = methods.index(NEW)
    for i, method in enumerate(methods):
        if method == NEW:
            continue
        difference = best[sem, :, -1] - best[i, :, -1]
        paired.append({'other_method': method, 'semanticopt_wins': int((difference > 1e-12).sum()),
                       'ties': int((np.abs(difference) <= 1e-12).sum()), 'semanticopt_losses': int((difference < -1e-12).sum()),
                       'mean_normalized_difference': float((normalized[sem, :, -1] - normalized[i, :, -1]).mean())})
    for filename, rows in [('final_scores.csv', final), ('final_scores_by_ml_model.csv', models),
                           ('convergence_by_trial.csv', curve_rows), ('average_rank_by_trial.csv', rank_rows),
                           ('average_rank_final.csv', sorted(final, key=lambda row: row['avg_rank'])),
                           ('normalized_task_curves.csv', task_rows), ('normalization_scales.csv', scales),
                           ('semanticopt_head_to_head.csv', paired)]:
        base.write_csv(OUT / filename, rows)
    draw(curves)
    draw(curves, rank=True)
    draw(curves, rounds=80)
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    previous.layout.save_json(OUT / 'audit.json', {'generated_at': generated, 'methods': methods,
        'excluded_methods': ['fsbo_minmax', 'rl_v14_fsbo_bolt_warm'], 'tasks': 132, 'seed': 1, 'attempts': 100,
        'score_weighting': 'task_proportion', 'classification_weight': 90 / 132, 'regression_weight': 42 / 132,
        'drop_worst_fraction': .2, 'manifest_sha256': protocol['manifest_sha256'],
        'reference_script_sha256': base.file_digest(base.REFERENCE), 'semanticopt_sources': sources,
        'semanticopt_status_counts': statuses, 'semanticopt_notes': dict(notes),
        'semanticopt_adapter': protocol['adapter'], 'semanticopt_adapter_sha256': protocol['adapter_sha256'],
        'corrected_rerun_only': True, 'prior_all_curve_points_reproduced': True,
        'independent_rank_check': True, 'independent_minmax_check': True, 'early_failure_ties': failure_ties,
        'input_sha256': {str(p): base.file_digest(p) for p in [Path(__file__), PRIOR / 'build_convergence.py',
            PRIOR / 'normalized_task_curves.csv', PRIOR / 'audit.json', SEM / 'protocol.json', SEM / 'task_index.json']}})
    table = '\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.6f} |" for r in final)
    (OUT / 'README.md').write_text(f'''# ML Convergence With SemanticOpt

Generated {generated}. All 11 methods cover the same 132 tasks, seed 1, and 100
actual evaluation attempts. SemanticOpt uses the corrected October 8 rerun;
the superseded repair-bug campaign is excluded. SemanticOpt status counts: {statuses}.

Normalization pools all finite measured scores from the 11 included methods per
task, drops the worst floor(20% * pool size), and min-max scales the incumbent,
clipped to [0,1]. Each task has equal weight: classification 90/132, regression
42/132. Failures consume an attempt and preserve the incumbent. Average ranks
use raw incumbents and average tied ranks, including failed initial incumbents.
Adding SemanticOpt changes every method's scale and rank; compare within this report.

| Method | Mean normalized score | Average rank |
| --- | ---: | ---: |
{table}

The original FSBO is retained. Standalone FSBO minmax and the incomplete RL-v14
FSBO/BOLT hybrid are excluded from the main 132-task, 100-round comparison.
`round80_all132/` truncates the same completed-method curves at round 80 while
retaining their 100-round normalization pools. `round80_matched_hybrid/` adds the
hybrid only on tasks with at least 80 committed attempts, using 80-round pools.

SemanticOpt uses Qwen3.5-9B with its ML adapter trained on 525 train80 trajectories,
plus the agreed ConfigSpace repair adaptation. Its 14-task preliminary validation
used test tasks. The historical ckpt32 training-lineage limitation and differing
historical timeout policies still apply. Results are descriptive and single-seed.

Prior curves were reproduced before adding SemanticOpt. Every new row passed
method, seed, dataset, algorithm, actual-evaluation, adapter, attempt count,
status, score-direction and incumbent checks. Independent ranking and min-max
checks passed. CSVs contain final scores, per-model results, per-round curves,
per-task measurements and SemanticOpt head-to-head comparisons; audit.json pins inputs.
''')
    print(table, flush=True)


if __name__ == '__main__':
    main()
