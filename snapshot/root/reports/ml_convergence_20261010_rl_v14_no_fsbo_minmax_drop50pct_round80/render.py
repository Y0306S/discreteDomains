"""Render rounds 1-80 from the existing 50%-trimmed convergence report."""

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

OUT = Path(__file__).resolve().parent
SOURCE = Path('/root/reports/ml_convergence_20261010_rl_v14_no_fsbo_minmax_drop50pct')
ROUNDS = 80


def main():
    spec = importlib.util.spec_from_file_location('source_plot', SOURCE / 'build_convergence.py')
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    with (SOURCE / 'convergence_by_trial.csv').open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['trial']) <= ROUNDS]
    curves = {}
    for row in rows:
        curves.setdefault(row['method'], []).append(row)
    for method, values in curves.items():
        values.sort(key=lambda row: int(row['trial']))
        assert [int(row['trial']) for row in values] == list(range(1, ROUNDS + 1)), method
    assert len(curves) == 10 and 'fsbo_minmax' not in curves
    methods = sorted(curves, key=lambda m: -float(curves[m][-1]['mean_norm']))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(13.4, 9.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.4, wspace=.2)
    panels = [(fig.add_subplot(grid[0, :]), 'mean_norm', 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            axis.step(np.arange(1, ROUNDS + 1), [float(row[field]) for row in curves[method]],
                      where='post', color=source.base.COLORS[method],
                      linewidth=2.9 if method == 'rl_v14' else 2,
                      linestyle='--' if method == 'rl_v14' else '-',
                      label=f"{source.base.LABELS[method]}: {float(curves[method][-1]['mean_norm']):.4f}",
                      zorder=5 if method == 'rl_v14' else 2)
        axis.set(xlim=(1, ROUNDS), ylim=(0, 1.02), xlabel='Actual evaluation attempts',
                 ylabel='Normalized best-so-far score', title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80])
        axis.grid(axis='y', alpha=.22)
    panels[0][0].legend(loc='lower right', ncol=3, frameon=False, fontsize=9,
                       title='Values at evaluation 80', title_fontsize=9)
    fig.suptitle('ML Test Convergence: RL-v14 + RGPE', fontsize=17, y=.975)
    fig.text(.5, .932, 'Seed 1 | 10 methods | Pooled min-max scale after dropping worst 50%',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .018, 'Rounds 1-80 shown; original 100-round normalization retained. FSBO min-max excluded.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / ('convergence_pooled_drop50pct_seed1.' + extension), dpi=180)
    plt.close(fig)
    for filename, values in [('convergence_by_trial.csv', rows),
                              ('scores_at_round80.csv', [curves[m][-1] for m in methods])]:
        with (OUT / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    audit = {'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'source': str(SOURCE), 'display_rounds': ROUNDS, 'normalization_pool_rounds': 100,
             'normalization': 'Original pooled min-max after dropping worst 50%; unchanged',
             'methods': methods, 'tasks': 132, 'classification_tasks': 90, 'regression_tasks': 42,
             'sources': {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                         for name in ['convergence_by_trial.csv', 'normalization_scales.csv', 'audit.json']}}
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (OUT / 'README.md').write_text('# Convergence Through Round 80\n\n'
        'This displays rounds 1-80 from the existing drop50pct report. The original\n'
        'normalization pools use all 100 rounds and are preserved, so every plotted\n'
        'point matches the source graph. Legend values and scores_at_round80.csv\n'
        'refer to round 80. All 132 tasks and the same ten methods are retained;\n'
        'FSBO min-max remains excluded. The original 100-round report is preserved.\n')
    print(json.dumps({'output': str(OUT), 'rounds': ROUNDS,
                      'scores': {m: float(curves[m][-1]['mean_norm']) for m in methods}}, indent=2))


if __name__ == '__main__':
    main()
