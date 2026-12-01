"""Round-80 comparison with an explicitly matched BOLT-warm-start cohort."""

import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path('/root/reports/ml_convergence_20261011_semanticopt')
HYBRID = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_fsbo_minmax_20261009')
NORMAL = Path('/root/blockdata/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_rationale_20261007')
ROUNDS = 80
NEW = 'rl_v14_fsbo_bolt_warm'
csv.field_size_limit(2**30)
sys.path.insert(0, str(HYBRID / 'code/examples/benchmark'))
import ml_run_archive as archive


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


spec = importlib.util.spec_from_file_location('source_plot', SOURCE / 'build_convergence.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
LABELS = dict(source.base.LABELS)
LABELS.update(rl_v14='RL-v14 + RGPE (original warm start)',
              rl_v14_fsbo_bolt_warm='RL-v14 + FSBO minmax (BOLT warm start)')
COLORS = dict(source.base.COLORS, rl_v14='#D65F16', rl_v14_fsbo_bolt_warm='#147D92')


def draw(curves, cls_count, rgs_count, destination, focused=False, full=False):
    methods = (['rl_v14', NEW] if focused else
               sorted(curves, key=lambda m: -curves[m]['mean_norm'][-1]))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(14.6, 10.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.44, wspace=.22)
    panels = [(fig.add_subplot(grid[0, :]), 'mean_norm', f'All {cls_count + rgs_count} tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'mean_cls_norm', f'Classification: {cls_count} tasks'),
              (fig.add_subplot(grid[1, 1]), 'mean_rgs_norm', f'Regression: {rgs_count} tasks')]
    for ax, field, title in panels:
        for method in methods:
            highlight = method in ('rl_v14', NEW, 'semanticopt')
            ax.step(range(1, ROUNDS + 1), curves[method][field], where='post',
                    color=COLORS[method], linewidth=2.8 if highlight else 1.6,
                    linestyle='-.' if method == 'semanticopt' else '--' if method == 'rl_v14' else '-',
                    alpha=1 if highlight or full else .7,
                    label=f'{LABELS[method]}: {curves[method]["mean_norm"][-1]:.4f}',
                    zorder=5 if highlight else 2)
        ax.set(xlim=(1, ROUNDS), ylim=(0, 1.02), title=title,
               xlabel='Actual evaluation attempts', ylabel='Normalized best-so-far score')
        ax.set_xticks([1, 3, 10, 20, 40, 60, 80])
        ax.grid(axis='y', alpha=.22)
    fig.legend(*panels[0][0].get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(.5, .047), ncol=2 if focused else 3, frameon=False,
               fontsize=9, title='Mean normalized scores at evaluation 80', title_fontsize=9)
    fig.suptitle('RL-v14: BOLT Versus Original Warm Starts' if focused else 'ML Convergence Through Round 80: SemanticOpt Added',
                 fontsize=17, y=.978)
    fig.text(.5, .938, 'Seed 1 | Pooled min-max after dropping the worst 20% | '
             + ('132-task completed-method comparison' if full else 'Same tasks and 80 attempts for every method'),
             ha='center', fontsize=10, color='#555555')
    footer = ('Original 100-round scales retained. Standalone FSBO minmax and the incomplete hybrid are excluded.'
              if full else 'Warm starts AND the BO arm differ; this does not isolate the warm-start effect. '
              'Standalone FSBO minmax excluded.')
    fig.text(.5, .02, footer, ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.865, bottom=.235 if not focused else .17, left=.075, right=.975)
    for extension in ('png', 'pdf'):
        fig.savefig(destination.with_suffix('.' + extension), dpi=180)
    plt.close(fig)


def main():
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    protocol = read(HYBRID / 'protocol.json')
    normal_protocol = read(NORMAL / 'protocol.json')
    source_audit = read(SOURCE / 'audit.json')
    assert protocol['seed'] == normal_protocol['seed'] == 1
    assert protocol['manifest_sha256'] == normal_protocol['manifest_sha256'] == source_audit['manifest_sha256']
    assert protocol['adapter_sha256'] == normal_protocol['adapter_sha256']
    assert protocol['warm_start_source'] == 'bolt_first3' and protocol['fsbo_target_scaling'] == 'minmax'
    perf, full_curves = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    with (SOURCE / 'normalized_task_curves.csv').open() as stream:
        for row in csv.DictReader(stream):
            perf[row['method']].setdefault(row['task_id'], [None] * 100)[int(row['trial']) - 1] = float(row['measured_perf'])
    original_methods = list(source_audit['methods'])
    assert len(original_methods) == 11 and 'semanticopt' in original_methods and 'fsbo_minmax' not in original_methods
    full_rows = []
    with (SOURCE / 'convergence_by_trial.csv').open() as stream:
        for row in csv.DictReader(stream):
            if int(row['trial']) > ROUNDS:
                continue
            full_rows.append(row)
            for field in ('mean_norm', 'mean_cls_norm', 'mean_rgs_norm'):
                full_curves[row['method']][field].append(float(row[field]))
    assert len(full_rows) == ROUNDS * len(original_methods) and all(len(v['mean_norm']) == 80 for v in full_curves.values())
    full = OUT / 'all132_completed_methods'
    full.mkdir(exist_ok=True)
    draw(full_curves, 90, 42, full / 'convergence_pooled_drop20pct_seed1', full=True)
    write_csv(full / 'convergence_by_trial.csv', full_rows)
    write_csv(full / 'scores_at_round80.csv', [r for r in full_rows if int(r['trial']) == 80])

    sources, excluded, states = [], [], Counter()
    index = read(HYBRID / 'task_index.json')
    assert len(index['tasks']) == 132
    for record in index['tasks']:
        key = record['task_id']
        progress = archive.load_json(HYBRID / 'sessions/ckpt32' / key / 'progress.json', {})
        attempts = progress.get('attempts', 0)
        if attempts < ROUNDS:
            excluded.append({'task_id': key, 'committed_attempts': attempts})
            continue
        assert record['method'] == 'ckpt32' and record['seed'] == 1
        # Read a single snapshot and truncate to committed rows, even if a worker advances.
        with archive.open_text(progress['trajectory'], newline='') as stream:
            text = stream.read()
        rows = list(csv.DictReader(io.StringIO(text)))[:ROUNDS]
        assert [int(r['iter_idx']) for r in rows] == list(range(ROUNDS)), key
        values = np.asarray([float(r['perf']) for r in rows])
        statuses = [r['evaluation_status'] for r in rows]
        assert set(statuses) <= {'SUCCESS', 'TIMEOUT', 'FAILED', 'ERROR'}
        success = np.asarray([s == 'SUCCESS' for s in statuses])
        assert np.isfinite(values[success]).all() and np.isneginf(values[~success]).all()
        assert all(r['algorithm'] == key.split('/')[-1] for r in rows)
        assert ((values[success] >= 0) & (values[success] <= 1)).all() if key.startswith('cls/') else (values[success] <= 0).all()
        assert np.allclose(np.maximum.accumulate(values), [float(r['best_so_far']) for r in rows], rtol=1e-12, atol=1e-12)
        perf[NEW][key] = values
        states.update(statuses)
        sources.append({'task_id': key, 'committed_attempts_at_snapshot': attempts,
                        'trajectory': progress['trajectory'], 'trajectory_snapshot_sha256': hashlib.sha256(text.encode()).hexdigest(),
                        'used_rows_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()})
    keys = sorted(perf[NEW])
    assert keys and all(set(keys) <= set(perf[m]) for m in original_methods)
    methods = original_methods + [NEW]
    measured = np.asarray([[perf[m][k][:ROUNDS] for k in keys] for m in methods])
    best = np.maximum.accumulate(measured, axis=2)
    norm, ranks = np.zeros_like(best), np.zeros_like(best)
    scales = []
    reference = source.analysis.reference
    for k, key in enumerate(keys):
        pool = sorted(measured[:, k, :][np.isfinite(measured[:, k, :])].tolist())
        dropped = math.floor(.2 * len(pool))
        scales.append({'task_id': key, 'pool_size': len(pool), 'n_dropped': dropped,
                       'scale_min': pool[dropped], 'scale_max': pool[-1]})
        for t in range(ROUNDS):
            scores = {m: float(best[j, k, t]) for j, m in enumerate(methods)}
            normalized = reference.normalize_from_pooled_drop_worst(scores, pool, drop_worst_frac=.2)
            with np.errstate(invalid='ignore'):
                ranked = reference.task_ranks(scores)
            failed = [m for m in methods if np.isneginf(scores[m])]
            if failed:
                for m in failed:
                    ranked[m] = (len(methods) - len(failed) + 1 + len(methods)) / 2
            for j, m in enumerate(methods):
                norm[j, k, t], ranks[j, k, t] = normalized[m], ranked[m]
        independent = np.clip((best[:, k] - pool[dropped]) / (pool[-1] - pool[dropped]), 0, 1)
        if pool[-1] > pool[dropped]:
            assert np.allclose(norm[:, k], independent, atol=1e-12)
    assert np.isfinite(norm).all() and (np.diff(norm, axis=2) >= -1e-12).all()
    assert np.allclose(ranks.sum(axis=0), len(methods) * (len(methods) + 1) / 2)
    cls = np.asarray([k.startswith('cls/') for k in keys])
    curves, curve_rows, task_rows, scores = {}, [], [], []
    for j, method in enumerate(methods):
        curves[method] = {'mean_norm': norm[j].mean(axis=0), 'mean_cls_norm': norm[j, cls].mean(axis=0),
                          'mean_rgs_norm': norm[j, ~cls].mean(axis=0)}
        scores.append({'method': method, 'tasks': len(keys), 'round': ROUNDS,
                       **{f: float(v[-1]) for f, v in curves[method].items()},
                       'avg_rank': float(ranks[j, :, -1].mean())})
        for t in range(ROUNDS):
            curve_rows.append({'method': method, 'trial': t + 1, 'tasks': len(keys),
                               **{f: float(v[t]) for f, v in curves[method].items()},
                               'avg_rank': float(ranks[j, :, t].mean())})
        for k, key in enumerate(keys):
            for t in range(ROUNDS):
                task_rows.append({'method': method, 'task_id': key, 'trial': t + 1,
                                  'measured_perf': measured[j, k, t], 'best_so_far': best[j, k, t],
                                  'normalized_best_so_far': norm[j, k, t], 'task_rank': ranks[j, k, t]})
    paired = []
    old, new = methods.index('rl_v14'), methods.index(NEW)
    for t in (3, 8, 20, 40, 80):
        d = best[new, :, t - 1] - best[old, :, t - 1]
        paired.append({'round': t, 'tasks': len(keys), 'bolt_warm_hybrid': float(norm[new, :, t - 1].mean()),
                       'original_warm_rgpe': float(norm[old, :, t - 1].mean()),
                       'normalized_difference': float((norm[new, :, t - 1] - norm[old, :, t - 1]).mean()),
                       'hybrid_wins': int((d > 1e-12).sum()), 'ties': int((np.abs(d) <= 1e-12).sum()),
                       'hybrid_losses': int((d < -1e-12).sum())})
    for filename, values in [('scores_at_round80.csv', sorted(scores, key=lambda r: -r['mean_norm'])),
                              ('convergence_by_trial.csv', curve_rows), ('normalized_task_curves.csv', task_rows),
                              ('normalization_scales.csv', scales), ('paired_comparison.csv', paired),
                              ('excluded_tasks.csv', excluded)]:
        if values:
            write_csv(OUT / filename, values)
    draw(curves, int(cls.sum()), int((~cls).sum()), OUT / 'convergence_pooled_drop20pct_seed1')
    draw(curves, int(cls.sum()), int((~cls).sum()), OUT / 'warm_start_comparison', focused=True)
    audit = {'generated_at': generated, 'tasks': len(keys), 'classification_tasks': int(cls.sum()),
             'regression_tasks': int((~cls).sum()), 'rounds': ROUNDS, 'drop_worst_fraction': .2,
             'normalization_pool_rounds': 80, 'methods': methods, 'task_ids': keys, 'excluded_tasks': excluded,
             'standalone_fsbo_minmax_excluded': True, 'hybrid_statuses_first80': dict(states),
             'shared_adapter_sha256': protocol['adapter_sha256'], 'manifest_sha256': protocol['manifest_sha256'],
             'confound': 'Warm starts and BO arm both change: original+RGPE versus BOLT+FSBO minmax',
             'equal_task_weighting': True, 'hybrid_sources': sources,
             'full132_plot': {'tasks': 132, 'methods': original_methods, 'normalization_pool_rounds': 100,
                              'plotted_points_copied_exactly_from_source': True},
             'input_sha256': {str(p): digest(p) for p in [Path(__file__), SOURCE / 'normalized_task_curves.csv',
                              SOURCE / 'convergence_by_trial.csv', SOURCE / 'audit.json', HYBRID / 'protocol.json',
                              NORMAL / 'protocol.json', HYBRID / 'warm_start_provenance.json']}}
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    table = '\n'.join(f'| {r["round"]} | {r["original_warm_rgpe"]:.6f} | {r["bolt_warm_hybrid"]:.6f} | {r["normalized_difference"]:+.6f} |' for r in paired)
    (OUT / 'README.md').write_text(f'''# Round-80 Convergence, Worst 20% Dropped

Generated {generated}. Main plot: identical {len(keys)} tasks with at least 80 committed
attempts in both RL-v14 runs, {int(cls.sum())} classification and {int((~cls).sum())} regression.
Each task has equal weight. No unobserved rounds are filled in. See excluded_tasks.csv.

The new run uses the same RL-v14 adapter, FSBO with minmax scaling, and the first
three chronological BOLT predictions, reevaluated without selecting them by score.
The original run uses RGPE and the original warm starts. Thus these curves compare
two complete recipes; rounds after initialization do not isolate warm-start causality.
The first-three-evaluation comparison directly compares the two initialization sets.

For each task the main plot pools finite measurements from the first 80 attempts
of the {len(methods)} included methods, drops the worst floor(20% * pool size), then min-max
normalizes each incumbent, clipping to [0,1]. Failures consume an attempt, retain
the incumbent, and do not set the scale. Original FSBO is retained; standalone
FSBO minmax is excluded. Ranks use raw incumbents with average ties. Adding the
hybrid and restricting the cohort/pool changes scales; compare scores within this report.

| Round | Original warm start + RGPE | BOLT warm start + FSBO minmax | Difference |
| --- | ---: | ---: | ---: |
{table}

warm_start_comparison.png shows only the two RL-v14 curves on the same {len(methods)}-method scales.
convergence_pooled_drop20pct_seed1.png shows all methods. PDF copies and per-task,
per-round data are included. This is a single-seed, completion-selected interim cohort.

all132_completed_methods/ contains the requested 20%-trimmed, round-80 counterpart
to the earlier 50% plot: the same 132 tasks, {len(original_methods)} completed methods, and their
100-round normalization pools including SemanticOpt. All {len(full_rows)} displayed points
are copied unchanged from the updated 20% report. That separate plot excludes the
incomplete hybrid. SemanticOpt uses the corrected October 8 rerun.
''')
    print(json.dumps({'tasks': len(keys), 'excluded': excluded, 'paired': paired, 'output': str(OUT)}, indent=2))


if __name__ == '__main__':
    main()
