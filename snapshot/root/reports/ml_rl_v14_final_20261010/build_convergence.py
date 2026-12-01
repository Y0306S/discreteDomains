"""Refresh the completed 132-task RL-v14 + RGPE convergence comparison."""

import csv
import importlib.util
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

OUT = Path(__file__).resolve().parent
PREVIOUS = Path('/root/reports/ml_rl_v14_interim_20261009/compare.py')
spec = importlib.util.spec_from_file_location('previous_comparison', PREVIOUS)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
previous.OUT = OUT
LABELS = dict(previous.LABELS, ckpt32_previous='ckpt32 previous*',
              ckpt32='ckpt32 retry5*', ckpt32_rgpe='ckpt32 LLM+RGPE*')
COLORS = {
    'rl_v14': '#B22222', 'fsbo_minmax': '#D27A17', 'ckpt32_previous': '#355C9A',
    'ckpt32_rgpe': '#20837B', 'rgpe': '#7459A3', 'tpe': '#4F4F4F',
    'ckpt32': '#738B37', 'bolt_ml': '#8C564B', 'lolbo': '#C15A9E',
    'fsbo': '#37A0BD', 'random_search': '#939393',
}


def score(perf, methods, keys):
    with np.errstate(invalid='ignore'):
        measured, best, norm, ranks = previous.score(perf, methods, keys)
    failure_ties = []
    # The reference's subtract-based tie check cannot compare two -infinities.
    for task, trial in np.argwhere(np.isneginf(best).sum(axis=0) > 1):
        mask = np.isneginf(best[:, task, trial])
        tied_rank = (len(methods) - int(mask.sum()) + 1 + len(methods)) / 2
        ranks[mask, task, trial] = tied_rank
        failure_ties.append({'task_id': keys[task], 'round': int(trial) + 1,
                             'methods': [m for m, failed in zip(methods, mask) if failed],
                             'average_rank': tied_rank})
    assert np.isfinite(best[:, :, -1]).all(), 'Expected a successful final incumbent for every method/task'
    assert np.allclose(ranks.sum(axis=0), len(methods) * (len(methods) + 1) / 2)
    return measured, best, norm, ranks, failure_ties


def draw(methods, norm, focused=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    displayed = (['rl_v14', 'fsbo_minmax', 'ckpt32_previous', 'rgpe', 'ckpt32_rgpe', 'tpe', 'ckpt32']
                 if focused else ['rl_v14'] + sorted(
                     (m for m in methods if m != 'rl_v14'),
                     key=lambda m: -norm[methods.index(m), :, -1].mean()))
    fig, axis = plt.subplots(figsize=(11.6, 7.2))
    fig.subplots_adjust(left=.085, right=.98, top=.85, bottom=.31)
    for method in displayed:
        values = norm[methods.index(method)].mean(axis=0)
        axis.plot(range(1, 101), values, color=COLORS[method],
                  linewidth=3 if method == 'rl_v14' else 1.65,
                  linestyle='--' if method in ('fsbo', 'lolbo', 'random_search') else '-',
                  zorder=5 if method == 'rl_v14' else 2, label=LABELS[method])
    axis.set(xlim=(1, 100), ylim=(.8, 1.0) if focused else (0, 1.01),
             xlabel='Evaluation round', ylabel='Mean normalized best-so-far score')
    axis.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    axis.grid(axis='y', alpha=.22)
    fig.suptitle('RL-v14 + RGPE: completed 132-task convergence' + (' (zoom)' if focused else ''),
                 fontsize=17, y=.97)
    fig.text(.5, .918, '100 evaluations per task | Seed 1 | 90 classification + 42 regression | Equal task weights',
             ha='center', fontsize=10, color='#555555')
    fig.legend(*axis.get_legend_handles_labels(), loc='lower center',
               bbox_to_anchor=(.5, .075), ncol=3, fontsize=10, frameon=False)
    fig.text(.5, .043, 'Pooled min-max after dropping the worst 20%; all 11 methods define each task\'s scale.',
             ha='center', fontsize=9, color='#555555')
    fig.text(.5, .017, '*Historical ckpt32 results retain the previously identified training-lineage limitation.',
             ha='center', fontsize=9, color='#555555')
    name = 'convergence_zoom' if focused else 'convergence'
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def main():
    prior_audit = json.loads((previous.PRIOR / 'audit.json').read_text())
    protocol = json.loads((previous.RL / 'protocol.json').read_text())
    assert previous.digest(previous.REFERENCE.read_bytes()) == prior_audit['reference_script_sha256']
    assert protocol['manifest_sha256'] == prior_audit['manifest_sha256'] and protocol['seed'] == 1
    perf = defaultdict(dict)
    curve_path = previous.PRIOR / 'normalized_task_curves.csv'
    with curve_path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            perf[row['method']].setdefault(row['task_id'], [None] * 100)[int(row['trial']) - 1] = float(row['measured_perf'])
    baseline_methods = list(prior_audit['methods'])
    keys = sorted(perf[baseline_methods[0]])
    assert len(keys) == 132 and all(sorted(perf[method]) == keys for method in baseline_methods)
    _, _, old_norm, old_rank, _ = score(perf, baseline_methods, keys)
    with (previous.PRIOR / 'final_scores.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            i = baseline_methods.index(row['method'])
            assert abs(old_norm[i, :, -1].mean() - float(row['mean_norm'])) < 1e-10
            assert abs(old_rank[i, :, -1].mean() - float(row['avg_rank'])) < 1e-10
    print('Reproduced all ten baseline scores and ranks.', flush=True)
    sources = []
    perf['rl_v14'], statuses, _ = previous.campaign(previous.RL, 'ckpt32', sources)
    assert sorted(perf['rl_v14']) == keys, 'RL-v14 must have 100 committed attempts on all 132 tasks'
    assert sum(statuses.values()) == 13200
    print(f'Verified all 132 RL-v14 trajectories: {statuses}', flush=True)
    methods = ['rl_v14'] + baseline_methods
    measured, best, norm, ranks, failure_ties = score(perf, methods, keys)
    cls = np.asarray([key.startswith('cls/') for key in keys])
    assert cls.sum() == 90 and (~cls).sum() == 42
    final, curves, task_rows, by_algorithm = [], [], [], []
    for j, method in enumerate(methods):
        final.append(dict(method=method, tasks=132, mean_norm=float(norm[j, :, -1].mean()),
                          avg_rank=float(ranks[j, :, -1].mean()),
                          mean_cls_norm=float(norm[j, cls, -1].mean()),
                          mean_rgs_norm=float(norm[j, ~cls, -1].mean()),
                          classification_weight=90 / 132, regression_weight=42 / 132,
                          **{f'mean_norm_at_{t}': float(norm[j, :, t - 1].mean())
                             for t in (3, 8, 10, 20, 25, 50, 75, 100)}))
        for t in range(100):
            curves.append(dict(method=method, trial=t + 1, tasks=132,
                               mean_norm=float(norm[j, :, t].mean()), avg_rank=float(ranks[j, :, t].mean())))
        for i, key in enumerate(keys):
            task_rows.append(dict(method=method, task_id=key, final_best=float(best[j, i, -1]),
                                  normalized_final=float(norm[j, i, -1]), final_rank=float(ranks[j, i, -1])))
        for algorithm in sorted({key.rsplit('/', 1)[-1] for key in keys}):
            mask = np.asarray([key.endswith('/' + algorithm) for key in keys])
            by_algorithm.append(dict(method=method, algorithm=algorithm, tasks=int(mask.sum()),
                                     mean_norm=float(norm[j, mask, -1].mean()),
                                     avg_rank=float(ranks[j, mask, -1].mean())))
    final.sort(key=lambda row: -row['mean_norm'])
    for filename, rows in [('final_scores.csv', final), ('convergence_by_trial.csv', curves),
                           ('per_task.csv', task_rows), ('by_algorithm.csv', by_algorithm)]:
        previous.save_csv(filename, rows)
    draw(methods, norm)
    draw(methods, norm, focused=True)
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    audit = dict(generated_at=generated, tasks=132, classification_tasks=90, regression_tasks=42,
                 methods=methods, seed=1, attempts_per_task=100, rl_status_counts=statuses,
                 rl_adapter=protocol['adapter'], rl_adapter_sha256=protocol['adapter_sha256'],
                 manifest_sha256=protocol['manifest_sha256'],
                 script_sha256=previous.digest(Path(__file__).read_bytes()),
                 shared_analysis_sha256=previous.digest(PREVIOUS.read_bytes()),
                 reference_sha256=previous.digest(previous.REFERENCE.read_bytes()),
                 baseline_data_sha256=previous.digest(curve_path.read_bytes()),
                 prior_audit_sha256=previous.digest((previous.PRIOR / 'audit.json').read_bytes()),
                 weighting='Equal weight for each of 132 tasks: classification 90/132, regression 42/132',
                 normalization='Per task: pool all finite evaluations from all 11 methods; drop worst 20%; min-max incumbent',
                 prior_scores_and_ranks_reproduced=True, all_132_rl_trajectories_verified=True,
                 early_failure_ties=failure_ties,
                 failure_tie_note='Methods with no successful incumbent share the average of the bottom ranks; final ranks unaffected',
                 trajectory_checks=['membership', 'seed', '100 sequential attempts', 'score direction',
                                    'failure and timeout statuses', 'committed progress', 'best-so-far consistency'],
                 rl_sources=sources)
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    table = '\n'.join(f"| {previous.LABELS[row['method']]} | {row['mean_norm']:.6f} | {row['avg_rank']:.3f} |"
                      for row in final)
    (OUT / 'README.md').write_text(f'''# RL-v14 + RGPE Final Convergence

Generated {generated}. All 132 tasks have 100 committed evaluations, seed 1.
There are 90 classification and 42 regression tasks; each task has equal weight.
RL-v14 has {statuses.get('SUCCESS', 0):,} successful evaluations and
{statuses.get('TIMEOUT', 0)} timeouts. Timeouts consume a round and retain the
previous incumbent.

Normalization follows the existing pooled min-max recipe: for each task, pool
all finite evaluation scores from all 11 methods, discard the worst 20%, and
normalize each round's best-so-far score using the remaining minimum and maximum.
Scores below/above that range are clipped to 0/1. Average ranks use raw incumbents
and average tied ranks. Early rounds where several methods have no successful
incumbent assign them the same average bottom rank; this corrects the reference
helper's subtraction of two negative infinities and does not alter final ranks.
Adding a method changes the normalization pool and rank
field, so compare methods within this report. The previous interim report used
only 130 completed tasks; this report includes the two final tasks as well.

| Method | Mean normalized score | Average rank |
| --- | ---: | ---: |
{table}

The historical ckpt32 variants retain the previously identified training-lineage
limitation. Evaluation timeouts differ across historical campaigns. This is a
single-seed benchmark; these descriptive scores do not isolate the benefit of RL
training from the changed optimization policy.

`convergence.png` and `.pdf` show all 11 completed methods. `convergence_zoom.png`
and `.pdf` show the seven leading methods over y=0.8..1.0 using the same scales.
CSV files contain final scores, every round, every task, and algorithm summaries.
`audit.json` records the trajectory checks and input hashes. SemanticOpt and the
new FSBO/BOLT hybrid remain incomplete and are not included in this cohort.
''')
    print(json.dumps({'generated_at': generated, 'tasks': 132, 'statuses': statuses,
                      'scores': final, 'output': str(OUT)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
