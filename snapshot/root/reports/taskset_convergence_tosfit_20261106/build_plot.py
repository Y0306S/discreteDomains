"""Add the completed TaskSet ToSFiT run on its common 20-task cohort."""
from collections import Counter
from datetime import datetime
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path('/root/reports/taskset_convergence_rl_fsbo_bora_20261106')
SHARED = Path('/root/reports/standardized_convergence_20261101/build_plots.py')
CAMPAIGN = Path('/root/data/cys/baseline/campaigns/taskset_tosfit_test200_20261105')
SCOPE = CAMPAIGN/'operations/scope_reduction_20261106/dispatch_scope.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tosfit(task):
    path = CAMPAIGN/'results'/(task + '.sqlite')
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=30) as db:
        db.execute('BEGIN')
        state = {k: json.loads(v) for k, v in db.execute(
            "SELECT key,value FROM state WHERE key IN ('identity','completion','paused','stop')")}
        rows = [(attempt, json.loads(payload)) for attempt, payload in
                db.execute('SELECT attempt,payload FROM rounds ORDER BY attempt')]
    return path, state, rows


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(shared, methods, means, ranks, rounds, ylim, filename, rank=False):
    values = ranks if rank else means
    fig, ax = plt.subplots(figsize=(12.8, 7.5), facecolor='white')
    for method in methods:
        observed = values[method]['all'][:rounds]
        x, y = shared.interpolate(observed)
        style = shared.STYLE[method]
        ax.plot(x, y, color=style['color'],
                linestyle='-' if style['transfer'] else ':', linewidth=2.5,
                label=f"{style['label']}  {observed[-1]:.3f}")
    ax.set(xlim=(1, rounds),
           ylim=(len(methods) + .2, .8) if rank else ylim,
           xlabel='Evaluation attempts per task',
           ylabel='Average rank (lower is better)' if rank else
                  'Mean normalized best-so-far score')
    if rank:
        ax.set_yticks(np.arange(1, len(methods) + 1))
    ax.set_xticks([v for v in (1, 10, 20, 40, 60, 80) if v <= rounds])
    ax.grid(axis='y', alpha=.18)
    ax.legend(loc='lower right', ncol=3, frameon=False, fontsize=9.5,
              title=f"{'Average rank' if rank else 'Score'} at attempt {rounds}",
              title_fontsize=10)
    fig.suptitle(f"TaskSet {'average rank' if rank else 'convergence'}",
                 fontsize=20, weight='bold', y=.97)
    fig.text(.5, .905, 'Same 20 held-out tasks · seed 1 · 80 observed attempts',
             ha='center', color='#555555', fontsize=11)
    note = ('Ranks computed per task among displayed methods; ties share rank. '
            if rank else 'Equal task weights; observed scores preserved. ')
    note += ('Shape-preserving interpolation between rounds.\nSolid: transfer learning / '
             'pretrained knowledge · dotted: no cross-task transfer.')
    fig.text(.5, .035, note, ha='center', fontsize=9.5, color='#555555')
    fig.subplots_adjust(left=.10, right=.975, top=.85, bottom=.18)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT/f'{filename}.{ext}', dpi=200)
    plt.close(fig)


def main():
    shared_spec = importlib.util.spec_from_file_location('shared_plotting', SHARED)
    shared = importlib.util.module_from_spec(shared_spec)
    shared_spec.loader.exec_module(shared)
    shared.STYLE['rl_fsbo'] = dict(label='RL + FSBO (cycle 1)', color='#B2182B', transfer=True)
    shared.STYLE['tosfit'] = dict(label='ToSFiT', color='#9C7425', transfer=True)

    prior = SOURCE/'per_task_curves.npz'
    prior_audit = json.loads((SOURCE/'audit.json').read_text())
    assert prior_audit['validation']['passed']
    assert sha(prior) == prior_audit['output_sha256'][prior.name]
    with np.load(prior, allow_pickle=False) as data:
        prior_methods = [str(v) for v in data['methods']]
        prior_tasks = [str(v) for v in data['task_ids']]
        prior_scores = data['scores'].copy()
    assert prior_scores.shape == (9, 200, 80)
    assert len(set(prior_tasks)) == 200 and np.isfinite(prior_scores).all()
    assert np.all(np.diff(prior_scores, axis=2) >= -1e-12)

    scope = json.loads(SCOPE.read_text())
    tasks = scope['allowed_tasks']
    assert len(tasks) == 20 and len(set(tasks)) == 20
    assert scope['round_limit'] == 80
    split = json.loads((CAMPAIGN/'assets/test200.json').read_text())
    assert set(tasks) <= set(split['test']) and not set(tasks) & set(split['train'])
    baselines = json.loads((CAMPAIGN/'assets/task_baselines.json').read_text())['tasks']
    positions = {task: i for i, task in enumerate(prior_tasks)}
    assert set(tasks) <= set(positions)
    order = [positions[task] for task in tasks]
    scores = prior_scores[:, order, :]

    tosfit = np.empty((20, 80), dtype=float)
    compact = []
    lengths = Counter()
    statuses = Counter()
    sources = []
    campaign_id = '32c63c838fbaebbceba8646592e7a8ee425c350b33d58823982436bd79837c42'
    for task_index, task in enumerate(tasks):
        path, state, rows = read_tosfit(task)
        assert state['identity'] == dict(campaign=campaign_id, method='tosfit', seed=1, task_id=task)
        assert state.get('paused') is None and len(rows) >= 80
        assert state['completion']['attempts'] == len(rows)
        assert [attempt for attempt, _ in rows] == list(range(1, len(rows) + 1))
        best = 0.0
        for attempt, payload in rows[:80]:
            evaluation = payload['evaluation']
            assert evaluation['status'] == 'success'
            objective = float(evaluation['objective'])
            score = float(evaluation['normalized_score'])
            info = evaluation['info']
            assert np.isfinite(objective) and 0 <= objective <= 1
            assert np.isfinite(score) and 0 <= score <= 1
            assert abs(score - (1.0 - objective)) <= 1e-12
            assert abs(objective - float(info['min_normalized_valid_outer'])) <= 1e-12
            assert info['protocol'] == dict(eval_every_n=1000, num_replicas=1, training_steps=1000)
            assert info['objective_metric'] == 'min_normalized_valid_outer'
            assert info['replicas_ok'] == info['replicas_total'] == 1
            initial = info['mean_init_valid_outer']
            minimum = info['mean_min_valid_outer']
            reference = info['best_val_reference']
            measurements = [initial, minimum, reference]
            measurements.extend(detail.get(key) for detail in info['replica_details']
                                for key in ('init_valid_outer', 'min_valid_outer'))
            assert all(isinstance(value, (int, float)) and math.isfinite(value)
                       for value in measurements), (task, attempt, 'nonfinite raw loss')
            assert math.isclose(reference, baselines[task]['best_val'], rel_tol=0, abs_tol=1e-10)
            expected = (1.0 if initial <= reference else
                        min(1.0, max(0.0, (minimum-reference)/(initial-reference))))
            assert math.isclose(objective, expected, rel_tol=1e-10, abs_tol=1e-12)
            assert math.isclose(evaluation['perf'], -objective, rel_tol=0, abs_tol=1e-12)
            best = max(best, score)
            assert math.isclose(payload['best_objective'], 1-best, rel_tol=0, abs_tol=1e-12)
            tosfit[task_index, attempt - 1] = best
            compact.append(dict(task=task, method='tosfit', attempt=attempt,
                                objective=objective, score=score,
                                best_score=best, initial_loss=initial,
                                minimum_loss=minimum, reference_loss=reference))
            statuses[evaluation['status']] += 1
        lengths[len(rows)] += 1
        assert np.all(np.diff(tosfit[task_index]) >= -1e-12)
        sources.append(dict(task=task, path=str(path), observations=len(rows),
                            sha256=sha(path),
                            completion=state.get('completion')))

    all_methods = prior_methods + ['tosfit']
    all_scores = np.concatenate([scores, tosfit[None]], axis=0)
    assert all_scores.shape == (10, 20, 80) and np.isfinite(all_scores).all()
    ranks = shared.per_task_ranks(all_scores)
    means = {method: dict(all=all_scores[i].mean(axis=0))
             for i, method in enumerate(all_methods)}
    mean_ranks = {method: dict(all=ranks[i].mean(axis=0))
                  for i, method in enumerate(all_methods)}
    for method in all_methods:
        for aggregate, raw in ((means, all_scores), (mean_ranks, ranks)):
            np.testing.assert_allclose(aggregate[method]['all'],
                                       [math.fsum(float(v) for v in raw[all_methods.index(method), :, t])/20
                                        for t in range(80)],
                                       atol=1e-12, rtol=0)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    draw(shared, all_methods, means, mean_ranks, 80, (.6, .9),
         'taskset_convergence_tosfit_round80')
    draw(shared, all_methods, means, mean_ranks, 80, (0., 1.),
         'taskset_convergence_tosfit_round80_full_range')
    draw(shared, all_methods, means, mean_ranks, 80, (0., 1.),
         'taskset_average_rank_tosfit_round80', rank=True)

    aggregate = [dict(method=method, label=shared.STYLE[method]['label'],
                      attempt=attempt + 1, tasks=20,
                      mean_score=float(means[method]['all'][attempt]),
                      mean_objective=float(1 - means[method]['all'][attempt]),
                      average_rank=float(mean_ranks[method]['all'][attempt]))
                 for method in all_methods for attempt in range(80)]
    final = sorted((row for row in aggregate if row['attempt'] == 80),
                   key=lambda row: -row['mean_score'])
    write_csv(OUT/'convergence_and_rank.csv', aggregate)
    write_csv(OUT/'round80_scores.csv', final)
    write_csv(OUT/'tosfit_per_task.csv', compact)
    write_csv(OUT/'method_styles.csv', [dict(method=method, **shared.STYLE[method],
                                              line_style='solid' if shared.STYLE[method]['transfer'] else 'dotted')
                                        for method in all_methods])
    np.savez_compressed(OUT/'per_task_curves.npz', methods=np.asarray(all_methods),
                        task_ids=np.asarray(tasks), scores=all_scores, ranks=ranks)
    audit = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                 campaign=str(CAMPAIGN), methods=all_methods, tasks=20,
                 common_observed_attempts=80, tosfit_recorded_lengths=dict(lengths),
                 tosfit_statuses=dict(statuses),
                 score='cumulative max of 1 minus native normalized validation objective',
                 cohort='The 20 tasks authorized in dispatch_scope.json; existing methods filtered from the fixed 200-task snapshot',
                 validation=dict(passed=True, exact_common_task_cohort=True,
                                 all_scores_finite=True, all_curves_monotone=True,
                                 all_tosfit_objectives_recomputed=True,
                                 all_raw_losses_finite=True, fixed_task_references_verified=True,
                                 saved_incumbents_verified=True, held_out_split_verified=True,
                                 all_protocols_match=True, all_ranks_recomputed=True),
                 input_sha256={str(path): sha(path) for path in
                               [prior, SOURCE/'audit.json', SHARED, Path(__file__), SCOPE,
                                CAMPAIGN/'settings.json', CAMPAIGN/'protocol.json',
                                CAMPAIGN/'assets/test200.json', CAMPAIGN/'assets/task_baselines.json']},
                 tosfit_sources=sources)
    audit['output_sha256'] = {path.name: sha(path) for path in OUT.iterdir()
                              if path.suffix in ('.png', '.pdf', '.svg', '.csv', '.npz')}
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    table = '\n'.join(f"| {row['label']} | {row['mean_score']:.6f} | {row['average_rank']:.4f} |"
                      for row in final)
    (OUT/'README.md').write_text(f'''# TaskSet convergence including ToSFiT

Generated {audit['generated_at']}. This report adds the completed ToSFiT run to the
existing TaskSet comparison on the same 20 held-out tasks, seed 1, and first 80
observed attempts per task. The broader fixed comparison remains in its original
200-task report; this 20-task cohort is used because the ToSFiT campaign was scoped
to these tasks.

![ToSFiT convergence](taskset_convergence_tosfit_round80.png)

| Method | Mean score at 80 (higher is better) | Average rank (lower is better) |
| --- | ---: | ---: |
{table}

Mean score is the equal-task average of the cumulative best-so-far `1 - objective`.
All 1,600 ToSFiT attempts were successful and finite. Existing method curves were
filtered from the fixed audited 200-task snapshot using the exact same 20 task IDs.
All ToSFiT objectives are independently recomputed from finite initial/minimum
validation losses and fixed task references; saved incumbents and protocol are checked.
Ranks are recomputed among all ten displayed methods. The full-range score and rank
figures, raw per-task curves, aggregate CSV, and audit metadata are included.

The subset contains 17 character RNN tasks and 3 convolutional fully connected tasks.
It was retained by completion/progress when the campaign scope was reduced, rather
than sampled randomly. These single-seed results describe this subset and cannot
establish performance on the full 200-task benchmark. Twelve tasks have 100 saved
attempts and eight have 80; only the first 80 are used for every task and method.

Reproduce: `python {OUT/'build_plot.py'}`.
''')
    print(json.dumps(dict(output=str(OUT), tosfit_statuses=dict(statuses),
                          tosfit_lengths=dict(lengths), round80=final), indent=2), flush=True)


if __name__ == '__main__':
    main()
