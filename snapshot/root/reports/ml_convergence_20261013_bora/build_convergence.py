"""Verify completed BORA outputs and add them to the existing ML comparisons."""

import csv
import importlib.util
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/ml_convergence_20261012_rl_v14_fsbo_bolt')
MAIN_PRIOR = Path('/root/reports/ml_convergence_20261011_semanticopt')
BORA = Path('/root/data/cys/baseline/campaigns/ml_bora_132_20261005')
spec = importlib.util.spec_from_file_location('completed_ml_plot', PRIOR / 'build_convergence.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base, analysis, archive = old.base, old.analysis, old.archive
base.LABELS['bora'] = 'BORA (ML)'
base.COLORS['bora'] = '#075B42'


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def reproduce(perf, methods, keys, directory):
    _, _, normalized, ranked, _ = old.previous.completed.score(perf, methods, keys)
    curves = old.aggregate(normalized, ranked, methods, keys)
    for filename in ('convergence_by_trial.csv', 'average_rank_by_trial.csv'):
        for row in read_csv(directory / filename):
            for field in row.keys() & curves[row['method']].keys():
                assert math.isclose(float(row[field]), curves[row['method']][field][int(row['trial']) - 1],
                                    rel_tol=1e-12, abs_tol=1e-12)


def load_bora(keys, manifest_hash):
    protocol = archive.load_json(BORA / 'protocol.json')
    assert base.file_digest(BORA / 'tasks_132.json') == protocol['manifest_sha256'] == manifest_hash
    assert protocol['methods'] == ['bora'] and protocol['seed'] == 1
    sources = []
    perf, counts, _ = analysis.campaign(BORA, 'bora', sources)
    assert sorted(perf) == keys and sum(counts.values()) == 13200
    statuses = {}
    for record in sources:
        key = record['task_id']
        progress = archive.load_json(BORA / 'sessions/bora' / key / 'progress.json')
        assert not progress['pending'] and progress['successful'] + progress['failed'] == 100
        path = Path(progress['trajectory'])
        assert path.is_relative_to(BORA / 'outputs/bora')
        config = archive.load_json(path.parent / 'config.json')
        dataset, algorithm = key.split('/')[1:]
        assert config['optimizer'] == 'bora' and config['seed'] == 1
        assert config['task_id'] == f'{dataset}_{algorithm}_bora'
        assert config['include_algorithms'] == [algorithm]
        assert config['metric'] == ('bal_acc' if key.startswith('cls/') else 'mse')
        with archive.open_text(path, newline='') as stream:
            text = stream.read()
        assert analysis.digest(text.encode()) == record['trajectory_sha256']
        rows = list(csv.DictReader(io.StringIO(text)))
        for row in rows:
            assert row['oracle_called'] == 'True'
            assert float(row['evaluation_limit_seconds']) == 2400
            assert json.loads(row['config_json'])['algorithm'] == algorithm
        statuses[key] = [row['evaluation_status'] for row in rows]
    compact_sources = [{k: r[k] for k in ('task_id', 'trajectory', 'trajectory_sha256',
                                         'attempts', 'successful', 'failed')} for r in sources]
    print('Verified BORA:', counts, flush=True)
    return perf, statuses, compact_sources, counts


def draw(curves, destination, rounds=100, ylim=(0.5, 1.0), rank=False):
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
            style = '--' if method in ('bora', 'rl_v14') else '-.' if method in ('semanticopt', 'fsbo_minmax') else '-'
            axis.step(range(1, rounds + 1), curves[method][field][:rounds], where='post',
                      color=base.COLORS[method], linewidth=3.1 if method == 'bora' else 1.8,
                      linestyle=style, label=f'{base.LABELS[method]}: {curves[method][main][rounds - 1]:.4f}',
                      zorder=6 if method == 'bora' else 2)
        axis.set(xlim=(1, rounds), ylim=(len(methods) + .1, .9) if rank else ylim,
                 xlabel='Actual evaluation attempts', title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([v for v in (1, 10, 20, 40, 60, 80, 100) if v <= rounds])
        if rank:
            axis.set_yticks(range(1, len(methods) + 1))
        axis.grid(axis='y', alpha=.22)
    fig.legend(*panels[0][0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .053),
               ncol=3, frameon=False, fontsize=9, title=f'All-task values at evaluation {rounds}', title_fontsize=10)
    fig.suptitle('ML Test ' + ('Average Rank' if rank else 'Convergence') + ': BORA Added', fontsize=17, y=.976)
    description = 'Raw best-so-far scores; ties share ranks' if rank else 'Pooled min-max after dropping the worst 20%'
    fig.text(.5, .94, f'Seed 1 | {len(methods)} completed methods | {description}', ha='center', fontsize=10, color='#555555')
    selection = 'Both FSBO minmax variants included.' if 'fsbo_minmax' in methods else 'Both FSBO minmax variants excluded; original FSBO retained.'
    fig.text(.5, .028, selection + ' Failed evaluations consume attempts and preserve the incumbent.',
             ha='center', fontsize=9, color='#555555')
    if not rank and ylim[0] > 0:
        fig.text(.5, .01, 'Values below 0.5 are outside the displayed range. Full-range plots are provided separately.',
                 ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.875, bottom=.265, left=.075, right=.975)
    suffix = '_y05' if not rank and ylim[0] == .5 else ''
    name = 'average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1' + suffix
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def build(perf, statuses, methods, keys, destination, provenance):
    measured, best, norm, ranked, failure_ties = old.previous.completed.score(perf, methods, keys)
    assert measured.shape == (len(methods), 132, 100)
    curves = old.aggregate(norm, ranked, methods, keys)
    with np.errstate(invalid='ignore'):
        differences = np.diff(np.sort(best, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    assert np.array_equal(ranked[:, separated], rankdata(-best, axis=0)[:, separated])
    scales, task_rows, curve_rows, rank_rows, final = [], [], [], [], []
    for k, key in enumerate(keys):
        pool = np.sort(measured[:, k][np.isfinite(measured[:, k])])
        dropped = math.floor(.2 * len(pool))
        lo, hi = pool[dropped], pool[-1]
        if hi > lo:
            direct = np.clip((best[:, k] - lo) / (hi - lo), 0, 1)
            assert np.allclose(norm[:, k], direct, rtol=1e-12, atol=1e-12)
        scales.append(dict(task_id=key, pool_size=len(pool), n_dropped_for_scale=dropped, scale_min=lo, scale_max=hi))
        for i, method in enumerate(methods):
            for t in range(100):
                task_rows.append(dict(method=method, task_id=key, task_type=key.split('/')[0], trial=t+1,
                    measured_perf=measured[i,k,t], best_so_far=best[i,k,t],
                    normalized_best_so_far=norm[i,k,t], task_rank=ranked[i,k,t],
                    evaluation_status=statuses[method][key][t]))
    for method in methods:
        counts = Counter(s for values in statuses[method].values() for s in values)
        assert sum(counts.values()) == 13200
        final.append(dict(method=method, tasks=132, **{f:float(v[-1]) for f,v in curves[method].items()},
                          attempts=13200, successful_evaluations=counts['SUCCESS'], timeouts=counts['TIMEOUT'],
                          failed_evaluations=counts['FAILED']+counts['ERROR']))
        for t in range(100):
            curve_rows.append(dict(method=method, trial=t+1, classification_tasks=90, regression_tasks=42,
                                   **{f:float(v[t]) for f,v in curves[method].items() if f.startswith('mean_')}))
            rank_rows.append(dict(method=method, trial=t+1, tasks=132,
                                  **{f:float(v[t]) for f,v in curves[method].items() if f.startswith('avg_rank')}))
    final.sort(key=lambda r: -r['mean_norm'])
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in [('final_scores.csv',final), ('average_rank_final.csv',sorted(final,key=lambda r:r['avg_rank'])),
                       ('convergence_by_trial.csv',curve_rows), ('average_rank_by_trial.csv',rank_rows),
                       ('normalized_task_curves.csv',task_rows), ('normalization_scales.csv',scales)]:
        base.write_csv(destination/name,rows)
    draw(curves,destination)
    draw(curves,destination/'round80',rounds=80)
    draw(curves,destination/'full_range',ylim=(0,1.02))
    draw(curves,destination,rank=True)
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    report = dict(provenance, generated_at=generated, methods=methods, tasks=132, seed=1, attempts=100,
                  drop_worst_fraction=.2, normalization_pool_rounds=100,
                  classification_weight=90/132, regression_weight=42/132,
                  independent_minmax_check=True, independent_rank_check=True, early_failure_ties=failure_ties)
    (destination/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    table='\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.6f} |" for r in final)
    (destination/'README.md').write_text(f'''# ML Convergence With BORA

Generated {generated}. All {len(methods)} methods cover the same 132 tasks
(90 classification, 42 regression), seed 1, and 100 actual evaluation attempts.
BORA has {provenance['bora_status_counts']}. Its completed archived outputs
were read and verified; no optimization or evaluation was rerun.

Classification uses balanced accuracy; regression uses negative MSE, so higher
stored scores are better for both. Each task pools finite measured scores across
the included methods and all 100 attempts, drops the worst floor(20% of the
pool), and scales incumbents to [0,1]. Failed calls consume one attempt and
preserve the incumbent. Each task has equal weight. Adding BORA changes the
normalization bounds and ranks of every method; compare values within this report.

| Method | Mean normalized score | Average rank |
| --- | ---: | ---: |
{table}

The main view retains the latest 0.5-1.0 axis limits. The round80 view uses the
same 100-attempt normalization pool; full_range shows 0-1.02. Average ranks use
raw incumbents and averaged ties. Both FSBO minmax variants are
{'included' if 'fsbo_minmax' in methods else 'excluded; original FSBO is retained'}.
The root comparison adds BORA to the previous 11-method selection; the
all_completed_methods directory adds BORA to all 13 previously completed methods.
OptFormer and ToSFiT remain incomplete and are excluded.

All prior curve and rank points were reproduced before adding BORA. BORA passed
task-manifest, seed, metric, 100-call budget, status, incumbent, and per-row oracle
checks. Independent normalization and rank checks passed. Input checksums and
per-task BORA trajectory checksums are recorded in audit.json. Per-task and
per-round values are supplied as CSV files. These are descriptive single-seed
results; historical ckpt32 training-lineage and timeout-policy limitations remain.
''')
    print(destination,flush=True)
    print(table,flush=True)


def main():
    prior = archive.load_json(PRIOR/'audit.json')
    main_prior = archive.load_json(MAIN_PRIOR/'audit.json')
    assert base.file_digest(base.REFERENCE) == prior['reference_script_sha256']
    assert prior['manifest_sha256'] == main_prior['manifest_sha256']
    perf,statuses = old.read_curves(PRIOR/'normalized_task_curves.csv')
    methods, main_methods = list(prior['methods']), list(main_prior['methods'])
    keys=sorted(perf[methods[0]])
    assert len(methods)==13 and len(main_methods)==11 and len(keys)==132
    assert all(sorted(perf[m])==keys for m in methods)
    reproduce(perf,methods,keys,PRIOR)
    reproduce(perf,main_methods,keys,MAIN_PRIOR)
    print('Reproduced both previous comparisons.',flush=True)
    perf['bora'],statuses['bora'],sources,counts=load_bora(keys,prior['manifest_sha256'])
    paths=[Path(__file__), PRIOR/'build_convergence.py',PRIOR/'normalized_task_curves.csv',
           PRIOR/'audit.json',MAIN_PRIOR/'audit.json',BORA/'protocol.json',BORA/'task_index.json']
    provenance=dict(manifest_sha256=prior['manifest_sha256'], reference_script_sha256=prior['reference_script_sha256'],
                    prior_all_curve_points_reproduced=True,bora_sources=sources,bora_status_counts=counts,
                    input_sha256={str(p):base.file_digest(p) for p in paths})
    build(perf,statuses,main_methods+['bora'],keys,OUT,provenance)
    build(perf,statuses,methods+['bora'],keys,OUT/'all_completed_methods',provenance)


if __name__=='__main__':
    main()
