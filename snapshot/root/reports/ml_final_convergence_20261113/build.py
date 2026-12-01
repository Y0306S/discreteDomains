"""Final ML comparison, preserving the historical task scales and 80-attempt budget."""
import collections
import csv
import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

OUT = Path(__file__).resolve().parent
ROOT = Path('/root/data/cys/baseline/campaigns/ml_orpo_fsbo120_20261109')
BASE = Path('/root/reports/ml_convergence_main_methods_20261101')
CKPT = Path('/root/reports/ml_ckpt32_fsbo_convergence_20261105/per_task_curves.csv')
REFERENCE = Path('/root/reports/ml_orpo_convergence_20261110/compare.py')
spec = importlib.util.spec_from_file_location('previous_plot', REFERENCE)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
LABELS, COLORS = dict(previous.LABELS), dict(previous.COLORS)
LABELS['orpo_rl_fsbo'] = 'ORPO + RL + FSBO'
ROUNDS = 80
csv.field_size_limit(2**28)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(scores, observed, cls, filename, lower=.5, common_only=False, panels=False):
    methods = sorted(scores, key=lambda m: -scores[m][:, -1].mean())
    common = np.logical_and.reduce([observed[m].all(axis=1) for m in methods])
    selected = common if common_only else np.ones(len(cls), dtype=bool)
    n = int(selected.sum())
    if panels:
        fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
        masks = [selected & cls, selected & ~cls]
        titles = [f'Classification ({int(masks[0].sum())} tasks)',
                  f'Regression ({int(masks[1].sum())} tasks)']
    else:
        fig, ax = plt.subplots(figsize=(13.5, 8.2))
        axes, masks, titles = [ax], [selected], ['']
    x = np.arange(1, ROUNDS + 1)
    dense = np.linspace(1, ROUNDS, 1265)
    for ax, mask, title in zip(axes, masks, titles):
        for method in methods:
            values = scores[method][mask].mean(axis=0)
            smooth = PchipInterpolator(x, values)(dense)
            np.testing.assert_allclose(PchipInterpolator(x, values)(x), values, atol=1e-12)
            assert np.diff(smooth).min() >= -1e-12
            label = f'{LABELS[method]}  {values[-1]:.4f}'
            missing = np.flatnonzero(~observed[method][mask].all(axis=0))
            if len(missing):
                label += ' *'
                split = max(0, int(missing[0]) - 1) + 1
                cut = dense <= split
                ax.plot(dense[cut], smooth[cut], color=COLORS[method], lw=1.9, label=label)
                cut = dense >= split
                ax.plot(dense[cut], smooth[cut], color=COLORS[method], lw=1.9, ls='--')
            else:
                ax.plot(dense, smooth, color=COLORS[method],
                        lw=3.3 if method == 'orpo_rl_fsbo' else 2.5 if method == 'orpo_fsbo' else 1.8,
                        ls=':' if method in ('tpe', 'lolbo') else '-', label=label,
                        zorder=5 if method == 'orpo_rl_fsbo' else 2)
        ax.set(xlim=(1, ROUNDS), ylim=(lower, 1.005),
               xlabel='Evaluation attempts per task', title=title)
        ax.set_xticks([1, 10, 20, 40, 60, 80])
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Mean normalized best-so-far score (higher is better)')
    if panels:
        handles, labels = axes[0].get_legend_handles_labels()
        # Endpoints differ by panel, so keep legends local.
        for ax in axes:
            ax.legend(loc='lower right', ncol=2, frameon=False, fontsize=8)
    else:
        axes[0].legend(loc='lower right', ncol=3, frameon=False, fontsize=9.5,
                       title='Values at attempt 80', title_fontsize=10)
    fig.suptitle('ML convergence · final ORPO + RL + FSBO results', fontsize=18, weight='bold', y=.97)
    fig.text(.5, .915, f'{n} matched tasks · seed 1 · 80 attempts · fixed historical normalization', ha='center', fontsize=11)
    foot = 'Equal task weights; shape-preserving smooth joins pass through all observed means. Timeout policies differ.'
    if not common_only:
        foot += '\n* Historical ckpt32 + FSBO retains one stopped task’s incumbent after attempt 73 (dashed segment).'
    else:
        foot += '\nObserved-only comparison: excludes cls/volkert/catboost for every method; no carried-forward attempts.'
    fig.text(.5, .035, foot, ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.16, left=.08, right=.98, wspace=.12)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{filename}.{ext}', dpi=180)
    plt.close(fig)


def main():
    manifest = json.loads((ROOT / 'tasks_120.json').read_text())
    keys = sorted('/'.join(task[k] for k in ('task_type', 'dataset', 'algorithm')) for task in manifest)
    assert len(keys) == len(set(keys)) == 120
    cls = np.array([k.startswith('cls/') for k in keys])
    assert cls.sum() == 78
    scales = {r['task_id']: (float(r['scale_min']), float(r['scale_max']))
              for r in csv.DictReader((BASE / 'normalization_scales.csv').open())}
    with np.load(BASE / 'per_task_curves.npz', allow_pickle=False) as data:
        order = [list(data['task_ids']).index(k) for k in keys]
        methods = list(data['methods'])
        scores = {m: data['normalized'][j, order, :ROUNDS].copy() for j, m in enumerate(methods)}
        raw = {m: np.maximum.accumulate(data['measured'][j, order, :ROUNDS], axis=1)
               for j, m in enumerate(methods)}
    observed = {m: np.ones((120, ROUNDS), dtype=bool) for m in methods}
    sources, audits = [], {}
    for stage, method in [('orpo', 'orpo_fsbo'), ('orpo_rl', 'orpo_rl_fsbo')]:
        complete = json.loads((ROOT / stage / 'evaluation_complete.json').read_text())
        assert complete['status'] == 'complete' and complete['tasks'] == 120
        assert complete['attempts'] == 9600 and complete['analysis_rounds'] == ROUNDS
        scores[method] = np.empty((120, ROUNDS))
        raw[method] = np.empty((120, ROUNDS))
        observed[method] = np.ones((120, ROUNDS), dtype=bool)
        statuses, proposal_sources = collections.Counter(), collections.Counter()
        retained, progress_states = 0, collections.Counter()
        for i, key in enumerate(keys):
            path = ROOT / stage / 'sessions' / key / 'progress.json'
            progress = json.loads(path.read_text())
            # One historical ORPO session retains a pending attempt96 from its
            # original100-attempt budget. It is outside the completed80-attempt slice.
            assert progress['attempts'] >= ROUNDS, (stage, key)
            assert not progress.get('pending', False) or progress['attempts'] > ROUNDS, (stage, key)
            trajectory = Path(progress['trajectory'])
            with trajectory.open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == progress['attempts'], (stage, key, len(rows), progress['attempts'])
            rows = rows[:ROUNDS]
            assert [int(r['iter_idx']) for r in rows] == list(range(ROUNDS)), (stage, key)
            values = np.array([float(r['perf']) for r in rows])
            assert not np.isnan(values).any() and not np.isposinf(values).any()
            best = np.maximum.accumulate(values)
            np.testing.assert_allclose(best, [float(r['best_so_far']) for r in rows], rtol=1e-10, atol=1e-10)
            lo, hi = scales[key]
            assert hi > lo
            raw[method][i] = best
            scores[method][i] = np.clip((best - lo) / (hi - lo), 0, 1)
            statuses.update(r.get('evaluation_status', 'UNKNOWN') for r in rows)
            proposal_sources.update(r.get('configuration_source', 'UNKNOWN') for r in rows)
            retained += progress['attempts']
            progress_states[progress.get('status', 'UNKNOWN')] += 1
            sources.append(dict(method=method, task=key, analysis_attempts=ROUNDS,
                                retained_attempts=progress['attempts'], trajectory=str(trajectory),
                                trajectory_sha256=sha(trajectory), progress_sha256=sha(path)))
        audits[method] = dict(completion_record=complete, statuses=dict(statuses),
                              proposal_sources=dict(proposal_sources), retained_attempts=retained,
                              saved_progress_statuses=dict(progress_states))
    method = 'ckpt32_fsbo'
    scores[method] = np.full((120, ROUNDS), np.nan)
    raw[method] = np.full((120, ROUNDS), np.nan)
    observed[method] = np.zeros((120, ROUNDS), dtype=bool)
    index = {k: i for i, k in enumerate(keys)}
    for row in csv.DictReader(CKPT.open()):
        if row['task'] not in index or int(row['attempt']) > ROUNDS:
            continue
        i, j = index[row['task']], int(row['attempt']) - 1
        scores[method][i, j] = float(row['normalized_best_so_far'])
        raw[method][i, j] = float(row['best_so_far'])
        observed[method][i, j] = row['observed'] == 'True'
    for method in scores:
        assert np.isfinite(scores[method]).all(), method
        assert (np.diff(scores[method], axis=1) >= -1e-12).all(), method
        assert scores[method].min() >= 0 and scores[method].max() <= 1
        for i, key in enumerate(keys):
            lo, hi = scales[key]
            np.testing.assert_allclose(scores[method][i], np.clip((raw[method][i] - lo) / (hi - lo), 0, 1), atol=1e-12)
    common = np.logical_and.reduce([o.all(axis=1) for o in observed.values()])
    assert common.sum() == 119
    final, curves, comparisons = [], [], []
    for method, values in scores.items():
        mean = values.mean(axis=0)
        final.append(dict(method=method, label=LABELS[method], tasks=120,
                          score20=mean[19], score40=mean[39], score80=mean[-1],
                          mean_rounds1_80=mean.mean(), classification80=values[cls, -1].mean(),
                          regression80=values[~cls, -1].mean(), observed_round80=int(observed[method][:, -1].sum()),
                          common119_score80=values[common, -1].mean()))
        for j in range(ROUNDS):
            curves.append(dict(method=method, attempt=j+1, mean_score=mean[j],
                               classification_score=values[cls, j].mean(), regression_score=values[~cls, j].mean(),
                               common119_score=values[common, j].mean(), observed_tasks=int(observed[method][:, j].sum())))
        if method != 'orpo_rl_fsbo':
            a, b = raw['orpo_rl_fsbo'][:, -1], raw[method][:, -1]
            ties = np.isclose(a, b, rtol=0, atol=1e-12)
            comparisons.append(dict(comparator=LABELS[method], rl_wins=int(((a>b)&~ties).sum()),
                                    rl_losses=int(((a<b)&~ties).sum()), ties=int(ties.sum()),
                                    normalized_gap=float((scores['orpo_rl_fsbo'][:, -1] - values[:, -1]).mean())))
    final.sort(key=lambda r: -r['score80'])
    write_csv('final_scores.csv', final)
    write_csv('convergence_by_attempt.csv', curves)
    write_csv('rl_head_to_head.csv', comparisons)
    write_csv('source_trajectories.csv', sources)
    names = list(scores)
    np.savez_compressed(OUT/'per_task_curves.npz', task_ids=np.array(keys), methods=np.array(names),
                        normalized=np.array([scores[m] for m in names]),
                        raw_incumbents=np.array([raw[m] for m in names]),
                        observed=np.array([observed[m] for m in names]))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    draw(scores, observed, cls, 'convergence')
    draw(scores, observed, cls, 'convergence_full_range', lower=0)
    draw(scores, observed, cls, 'convergence_common119', common_only=True)
    draw(scores, observed, cls, 'convergence_by_task_type', panels=True)
    audit = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                 campaign=str(ROOT), tasks=120, classification=78, regression=42, rounds=ROUNDS,
                 seed=1, methods=len(scores), stages=audits,
                 normalization='Unchanged historical per-task pooled minmax bounds, worst20% dropped only to set bounds; clip0..1; equal task weights.',
                 normalization_sha256=sha(BASE/'normalization_scales.csv'),
                 baseline_snapshot_sha256=sha(BASE/'per_task_curves.npz'),
                 task_manifest_sha256=sha(ROOT/'tasks_120.json'),
                 ckpt32_fsbo_sha256=sha(CKPT), script_sha256=sha(Path(__file__)),
                 final_scores=final, observed_only_tasks=119,
                 observed_only_excluded=[k for k, keep in zip(keys, common) if not keep],
                 checks=['Both new methods cover all120 tasks and first80 contiguous committed attempts.',
                         'Saved incumbents reproduced from measured scores; all normalized curves independently reproduced.',
                         'All mean curves monotonic; PCHIP joins preserve every observed mean without overshoot.'],
                 limitations=['Single seed; descriptive results, not evidence of statistical significance.',
                              'Historical timeout, initialization, adapters and ToSFiT schedules differ; historical ckpt32 lineage caveat remains.',
                              'Historical ckpt32+FSBO stops one task at73; explicit dashed carry in120-task plot; separate119-task observed-only plot.',
                              'Fixed normalization clips improvements above historical maxima; no scales refitted using the new results.',
                              'Timeouts/failures consume attempts and retain the incumbent; all budgeted attempts included.'])
    audit['out_of_scope_pending'] = 'ORPO Diabetes130US/xgboost retains a pending attempt96 under the original100-attempt policy; only its first80 committed attempts are included.'
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    lines = ['# Final ML convergence with ORPO + RL + FSBO', '',
             f"Generated {audit['generated_at']}. Both new evaluations completed all 120 task budgets (80 attempts each).",
             'The RL stage has exactly 9,600 committed attempts. ORPO attempts beyond80 are preserved but excluded.', '',
             '![Final convergence](convergence.png)', '',
             'Fixed 120-task manifest: 78 classification and42 regression tasks, seed1, equal task weights.',
             'The normalization is unchanged from the earlier ML plot; y-axis0.5–1.0. The full-range plot is also available.', '',
             '| Method | Attempt20 | Attempt80 | Mean attempts1–80 |', '|---|---:|---:|---:|']
    lines.extend(f"| {r['label']} | {r['score20']:.4f} | {r['score80']:.4f} | {r['mean_rounds1_80']:.4f} |" for r in final)
    lines.extend(['', '## Validation and limits', ''] + ['- '+s for s in audit['checks'] + audit['limitations']])
    lines.extend(['', '## Files', '',
                  '- convergence.{png,pdf,svg}: final120-task comparison.',
                  '- convergence_common119.{png,pdf,svg}: all methods on119 fully observed tasks.',
                  '- convergence_full_range.{png,pdf,svg}: full0–1 vertical range.',
                  '- convergence_by_task_type.{png,pdf,svg}: classification and regression.',
                  '- final_scores.csv, convergence_by_attempt.csv, rl_head_to_head.csv: numerical results.',
                  '- per_task_curves.npz, source_trajectories.csv, audit.json: source data and validation.',
                  '', 'Reproduce: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python '+str(OUT/'build.py')+'`'])
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(final_scores=final, stages=audits, rl_head_to_head=comparisons), indent=2))


if __name__ == '__main__':
    main()
