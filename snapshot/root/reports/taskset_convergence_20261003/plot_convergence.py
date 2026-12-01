"""Plot TaskSet scores from verified histories or redraw their saved snapshot."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path('/root/data/logs/taskset_major_families_cpu_20260929')
FSBO = Path('/root/data/logs/taskset_fsbo_test210_20261002')
RGPE = Path('/root/data/logs/taskset_rgpe_test210_20261003')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'code'))
from mindware.domains.history import load_openbox_history

BUDGET = 100
PROTOCOL = {'training_steps': 1000, 'eval_every_n': 1000, 'num_replicas': 1}
METRIC = 'min_normalized_valid_outer'
BASE_METHODS = ['random', 'tpe', 'lolbo']
METHODS = BASE_METHODS + ['fsbo', 'rgpe']
ROOTS = {**dict.fromkeys(BASE_METHODS, BASE), 'fsbo': FSBO, 'rgpe': RGPE}
LABELS = {'random': 'Random search', 'tpe': 'TPE', 'lolbo': 'LOLBO', 'fsbo': 'FSBO', 'rgpe': 'RGPE'}
COLORS = {'random': '#777777', 'tpe': '#0072B2', 'lolbo': '#D55E00', 'fsbo': '#009E73', 'rgpe': '#6A3D9A'}
STYLES = {'random': '--', 'tpe': '-', 'lolbo': '-.', 'fsbo': '-', 'rgpe': ':'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_run(root, method, task, result, baseline):
    job = result['job']
    assert job['method'] == method and job['side'] == 'test' and job['task_id'] == task
    assert result['returncode'] == 0 and not result.get('dummy', False)
    assert result['n_observations'] == BUDGET
    path = root / 'test' / task / method / 'seed1/history.json'
    history = load_openbox_history(path)
    meta = history['meta_info']
    assert history['task_id'] == task and meta['domain'] == 'taskset'
    assert meta['optimizer'] == method and meta['seed'] == 1
    assert not meta.get('dummy', False)
    rows = history['observations']
    assert len(rows) == BUDGET
    best, successes, series, failures = 1.0, 0, [], []
    for number, row in enumerate(rows, 1):
        info = row['extra_info']['info']
        assert info['protocol'] == PROTOCOL, (task, method, number, info.get('protocol'))
        assert info['objective_metric'] == METRIC
        raw = float(row['objectives'][0])
        success = row['trial_state'] == 0 and math.isfinite(raw)
        if success:
            assert 0 <= raw <= 1, (task, method, number, raw)
            assert math.isclose(raw, info[METRIC], abs_tol=1e-12)
            assert math.isclose(info['best_val_reference'], baseline['best_val'], abs_tol=1e-10)
            initial, minimum, reference = (
                info['mean_init_valid_outer'], info['mean_min_valid_outer'], info['best_val_reference'])
            expected = (1.0 if initial <= reference else
                        min(1.0, max(0.0, (minimum-reference)/(initial-reference))))
            assert math.isclose(raw, expected, rel_tol=1e-10, abs_tol=1e-12)
            best = min(best, raw)
            successes += 1
        else:
            failures.append({'task': task, 'method': method, 'round': number,
                             'error': info.get('error'), 'trial_state': row['trial_state']})
        series.append({'task': task, 'method': method, 'seed': 1, 'round': number,
                       'successful': success, 'recorded_objective': raw,
                       'best_normalized_loss': best, 'best_normalized_score': 1-best})
    assert successes == result['n_successful'], (task, method, successes)
    curve = np.array([r['best_normalized_loss'] for r in series])
    assert np.all(np.diff(curve) <= 1e-12)
    return curve, series, failures


def draw_convergence(comparisons, aggregates):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    axes = [ax]
    x = np.arange(1, BUDGET+1)
    for ax, (cohort, cohort_tasks, methods, title) in zip(axes, comparisons):
        for method in methods:
            score = 1 - aggregates[(cohort, method)]
            ax.plot(x, score, label=f'{LABELS[method]} ({score[-1]:.4f})',
                    color=COLORS[method], linestyle=STYLES[method], linewidth=2.2)
        ax.set_xlabel('Evaluations used (including failed attempts)', labelpad=9)
        ax.set_xlim(1, 100)
        ax.set_xticks([1, 20, 40, 60, 80, 100])
        ax.grid(axis='y', color='#dddddd', linewidth=0.7)
        ax.legend(title='Method (score at evaluation 100)', frameon=False,
                  loc='lower right', fontsize=10)
    axes[0].set_ylim(0.4, 0.9)
    axes[0].set_ylabel('Mean best normalized score (1 - loss)\nHigher is better', labelpad=10)
    fig.suptitle('TaskSet Test Convergence', fontsize=18, fontweight='bold', y=.985)
    fig.text(.5, .918, 'All 210 test tasks | Seed 1 | 100 evaluations per task | Equal weight per task',
             ha='center', color='#555555', fontsize=11)
    fig.text(.5, .025,
             'All five methods completed all 210 budgets. Failed attempts retain the previous best.',
             ha='center', color='#555555', fontsize=10)
    fig.subplots_adjust(left=.11, right=.97, bottom=.16, top=.86)
    fig.savefig(OUT/'convergence_taskset_test.png', dpi=180)
    fig.savefig(OUT/'convergence_taskset_test.pdf')
    plt.close(fig)


def redraw_snapshot():
    metadata = read(OUT/'manifest.json')
    path = OUT/'convergence.csv'
    if digest(path) != metadata['outputs'][path.name]:
        raise ValueError('Saved convergence CSV does not match its manifest')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(METHODS) * BUDGET
    aggregates = {}
    for method in METHODS:
        selected = [row for row in rows if row['method'] == method]
        assert [int(row['round']) for row in selected] == list(range(1, BUDGET+1))
        assert all(row['cohort'] == 'all_test210' and int(row['n_tasks']) == 210
                   for row in selected)
        loss = np.array([float(row['mean_best_normalized_loss']) for row in selected])
        score = np.array([float(row['mean_best_normalized_score']) for row in selected])
        assert np.allclose(score, 1-loss, rtol=0, atol=1e-12)
        assert np.all((score >= 0) & (score <= 1)) and np.all(np.diff(score) >= -1e-12)
        aggregates[('all_test210', method)] = loss
    draw_convergence([('all_test210', metadata['test_tasks'], METHODS, 'All 210 test tasks')],
                     aggregates)
    metadata.update(plot_metric='mean_best_normalized_score', higher_is_better=True,
                    plot_transform='1 - mean_best_normalized_loss',
                    plot_y_limits=[0.4, 0.9],
                    redrawn_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                    redraw_source='Existing convergence.csv; original snapshot and CSVs retained',
                    redraw_script_sha256=digest(__file__))
    for name in ['convergence_taskset_test.png', 'convergence_taskset_test.pdf']:
        metadata['outputs'][name] = digest(OUT/name)
    (OUT/'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'redrawn': str(OUT), 'metric': metadata['plot_metric'],
                      'final_scores': {method: float(1-aggregates[('all_test210', method)][-1])
                                       for method in METHODS}}, indent=2))


def main():
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    split = read(BASE / 'split.json')
    tasks = sorted(split['test'])
    assert len(tasks) == len(set(tasks)) == 210
    assert not set(tasks).intersection(split['train'])
    for root in (FSBO, RGPE):
        other_split = read(root / 'split.json')
        assert len(other_split['test']) == 210 and set(tasks) == set(other_split['test'])
        assert not set(tasks).intersection(other_split['train'])
        assert digest(BASE/'task_baselines.json') == digest(root/'task_baselines.json')
    baselines = read(BASE/'task_baselines.json')['tasks']

    records = {}
    for method in METHODS:
        for task in tasks:
            result = read(ROOTS[method]/'results'/f'test.{method}.{task}.json')
            assert result['n_observations'] == BUDGET
            records[(method, task)] = result
    print('Frozen snapshot: all five methods on the same 210 completed test tasks.', flush=True)

    curves, trial_rows, failures, sources = {}, [], [], []
    for index, ((method, task), result) in enumerate(records.items(), 1):
        root = ROOTS[method]
        curve, rows, failed = load_run(root, method, task, result, baselines[task])
        curves[(method, task)] = curve
        trial_rows.extend(rows)
        failures.extend(failed)
        sources.append({'task': task, 'method': method, 'successful': result['n_successful'],
                        'finished_at': result.get('finished_at'), 'archive': result.get('archive')})
        if index % 25 == 0 or index == len(records):
            print(f'Validated {index}/{len(records)} histories.', flush=True)

    comparisons = [
        ('all_test210', tasks, METHODS, 'All 210 test tasks'),
    ]
    aggregate_rows, final_rows, aggregates = [], [], {}
    for cohort, cohort_tasks, methods, title in comparisons:
        for method in methods:
            matrix = np.stack([curves[(method, t)] for t in cohort_tasks])
            mean = matrix.mean(axis=0)
            assert np.all(np.isfinite(mean)) and np.all(np.diff(mean) <= 1e-12)
            aggregates[(cohort, method)] = mean
            for number, value in enumerate(mean, 1):
                aggregate_rows.append({'cohort': cohort, 'method': method, 'round': number,
                                       'n_tasks': len(cohort_tasks), 'mean_best_normalized_loss': value,
                                       'mean_best_normalized_score': 1-value})
            final_rows.append({'cohort': cohort, 'method': method, 'n_tasks': len(cohort_tasks),
                               'round_100_mean_best_loss': mean[-1],
                               'round_100_mean_best_score': 1-mean[-1],
                               'mean_loss_over_rounds_1_to_100': mean.mean(),
                               'failed_evaluations': sum(f['method']==method and f['task'] in cohort_tasks
                                                         for f in failures)})

    write_csv(OUT/'convergence.csv', aggregate_rows)
    write_csv(OUT/'final_scores.csv', final_rows)
    write_csv(OUT/'per_task_curves.csv', trial_rows)
    draw_convergence(comparisons, aggregates)

    metadata = {'snapshot_started_at': started,
                'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                'test_tasks': tasks, 'shared_completed_tasks': tasks,
                'cohort_sizes': {'all_test210': len(tasks)}, 'methods': METHODS,
                'seed': 1, 'budget': BUDGET, 'protocol': PROTOCOL, 'objective_metric': METRIC,
                'normalization': 'clip((min_valid_outer - baseline_best)/(init_valid_outer - baseline_best), 0, 1); 1 if init <= baseline_best',
                'aggregation': 'cumulative minimum per task; arithmetic mean across a fixed set of equally weighted tasks',
                'plot_metric': 'mean_best_normalized_score', 'higher_is_better': True,
                'plot_transform': '1 - mean_best_normalized_loss',
                'plot_y_limits': [0.4, 0.9],
                'failures': failures, 'failed_trial_policy': 'Consume a slot and retain the previous best; use loss 1 before any success',
                'partial_runs': 'Excluded from the fixed 100-round comparison; never padded to claim completion',
                'scientific_scope': 'Convergence of validation objective on held-out task IDs, not final TEST-split generalization loss',
                'script_sha256': digest(__file__), 'split_sha256': digest(BASE/'split.json'),
                'method_split_sha256': {method: digest(root/'split.json') for method, root in ROOTS.items()},
                'baseline_sha256': digest(BASE/'task_baselines.json'),
                'validated_history_count': len(records), 'validated_evaluation_count': len(trial_rows),
                'sources': sources, 'final_scores': final_rows,
                'outputs': {name: digest(OUT/name) for name in
                            ['convergence.csv', 'final_scores.csv', 'per_task_curves.csv',
                             'convergence_taskset_test.png', 'convergence_taskset_test.pdf']}}
    (OUT/'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    lines = ['# TaskSet Test Convergence', '', f'Snapshot: {started}', '',
             '![Convergence](convergence_taskset_test.png)', '',
             '## Method', '',
             '- Random search, TPE, LOLBO, FSBO and RGPE on the same 210 completed test tasks.',
             '- X: actual evaluated configurations, including failed evaluations, from 1 through 100.',
             '- Y: mean best-so-far normalized score = 1 - normalized loss; higher is better. Displayed bounds: 0.4 to 0.9.',
             '- Each task has equal weight; task-family weights follow their task counts.',
             '- The saved oracle normalization is reused; no additional pooled min-max scaling or trimming.',
             '- Failed evaluations carry forward the incumbent and consume a slot. Partial runs are excluded.',
             '- Training IDs are excluded. All saved task/method/seed identities and per-evaluation protocols were checked.',
             '- Every successful objective was checked against the stored raw losses and baseline reference.',
             '- Completed archives were read with the existing manifest/history checksum validation helper.',
             '- The metric is VALID_OUTER on held-out tasks, not the separately recorded final TEST loss.',
             '- All five methods have complete budgets. This comparison uses one seed per task.',
             '- The prior 50-task FSBO snapshot is preserved in `previous_snapshot_20261003.tar.gz`.', '',
             '## Final Scores', '',
             '| Comparison | Method | Tasks | Mean best loss | Mean best score (1 - loss) | Failed evaluations |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in final_rows:
        lines.append(f"| {row['cohort']} | {LABELS[row['method']]} | {row['n_tasks']} | "
                     f"{row['round_100_mean_best_loss']:.6f} | {row['round_100_mean_best_score']:.6f} | {row['failed_evaluations']} |")
    lines += ['', '## Files', '',
              '- `convergence_taskset_test.png` and `.pdf`: combined figure.',
              '- `convergence.csv`: means for every round and comparison.',
              '- `final_scores.csv`: endpoint scores and mean loss across rounds.',
              '- `per_task_curves.csv`: extracted observations and per-task incumbents.',
              '- `manifest.json`: frozen task membership, source references, failures and hashes.',
              '- `plot_convergence.py`: reruns the snapshot on current completed results.', '']
    lines.insert(-1, '- `plot_convergence.py --redraw-only`: redraws the existing CSV snapshot without rereading run histories.')
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps({'output': str(OUT), 'cohort_sizes': metadata['cohort_sizes'],
                      'evaluations': len(trial_rows), 'failures': failures, 'final_scores': final_rows}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--redraw-only', action='store_true',
                        help='Redraw the existing verified CSV snapshot without loading run histories')
    args = parser.parse_args()
    if args.redraw_only:
        redraw_snapshot()
    else:
        main()
