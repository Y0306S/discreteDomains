"""Redraw the completed RL-v14 hybrid convergence at round 80 with y in [0.5, 1.0].

Curves are read unchanged from the parent report (100-round normalization scales retained).
"""

import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent
ROUNDS, YLIM = 80, (0.5, 1.0)
spec = importlib.util.spec_from_file_location('rl_v14_fsbo_bolt_plot', SOURCE / 'build_convergence.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
base, NEW = source.base, source.NEW


def read_curves(report):
    curves = defaultdict(dict)
    with (report / 'convergence_by_trial.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            for field in ('mean_norm', 'mean_cls_norm', 'mean_rgs_norm'):
                curves[row['method']].setdefault(field, [None] * 100)[int(row['trial']) - 1] = float(row[field])
    assert all(None not in v for c in curves.values() for v in c.values())
    return {m: {f: np.array(v) for f, v in fields.items()} for m, fields in curves.items()}


def draw(curves, destination):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    methods = sorted(curves, key=lambda m: curves[m]['mean_norm'][ROUNDS - 1], reverse=True)
    fig = plt.figure(figsize=(14.2, 10.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=.43, wspace=.21)
    panels = [(fig.add_subplot(grid[0, :]), 'mean_norm', 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            style = '--' if method == 'rl_v14' else '-.' if method in ('semanticopt', 'fsbo_minmax') else '-'
            axis.step(range(1, ROUNDS + 1), curves[method][field][:ROUNDS], where='post',
                      color=base.COLORS[method], linewidth=3.1 if method == NEW else 1.8, linestyle=style,
                      label=f"{base.LABELS[method]}: {curves[method]['mean_norm'][ROUNDS - 1]:.4f}",
                      zorder=6 if method == NEW else 2)
        axis.set(xlim=(1, ROUNDS), ylim=YLIM, xlabel='Actual evaluation attempts', title=title,
                 ylabel='Normalized best-so-far score')
        axis.set_xticks([1, 10, 20, 40, 60, 80])
        axis.grid(axis='y', alpha=.22)
    fig.legend(*panels[0][0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, .046),
               ncol=3, frameon=False, fontsize=9, title=f'Values at evaluation {ROUNDS}', title_fontsize=10)
    fig.suptitle('ML Test Convergence: Completed RL-v14 Hybrid (round 80)', fontsize=17, y=.976)
    fig.text(.5, .94, f'Seed 1 | {len(methods)} completed methods | Pooled min-max after dropping the worst 20% '
             '(100-round scales) | y-axis 0.5-1.0', ha='center', fontsize=10, color='#555555')
    footer = 'Standalone FSBO minmax included.' if 'fsbo_minmax' in methods else 'Standalone FSBO minmax excluded; original FSBO retained.'
    fig.text(.5, .018, footer + ' Timeouts consume attempts and preserve the incumbent. Values below 0.5 (early rounds) are off-axis.',
             ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.875, bottom=.255, left=.075, right=.975)
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'convergence_pooled_drop20pct_seed1_round80_y05.{extension}', dpi=180)
    plt.close(fig)
    for method in methods:
        print(f"{destination.name:32s} {base.LABELS[method]:34s} {curves[method]['mean_norm'][ROUNDS - 1]:.4f}")


def main():
    draw(read_curves(SOURCE), OUT)
    draw(read_curves(SOURCE / 'without_standalone_fsbo_minmax'), OUT / 'without_standalone_fsbo_minmax')


if __name__ == '__main__':
    main()
