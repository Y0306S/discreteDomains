"""Redraw the 11-method ML convergence (no FSBO minmax, standalone or hybrid) with y in [0.5, 1.0]."""

import csv
import importlib.util
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path('/root/reports/ml_convergence_20261011_semanticopt')
YLIM = (0.5, 1.0)
spec = importlib.util.spec_from_file_location('semanticopt_plot', SOURCE / 'build_convergence.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
base = source.base


def read_curves():
    curves = defaultdict(dict)
    with (SOURCE / 'convergence_by_trial.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ('mean_norm', 'mean_cls_norm', 'mean_rgs_norm'):
            curves[row['method']].setdefault(field, [None] * 100)[int(row['trial']) - 1] = float(row[field])
    curves = {m: {f: np.array(v) for f, v in fields.items()} for m, fields in curves.items()}
    assert len(curves) == 11 and not any(m.startswith('fsbo_minmax') or 'fsbo_bolt' in m for m in curves)
    assert all(None not in list(v) for c in curves.values() for v in c.values())
    return curves


def draw(curves, rounds=100):
    plt = base.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    methods = sorted(curves, key=lambda m: curves[m]['mean_norm'][rounds - 1], reverse=True)
    fig = plt.figure(figsize=(13.4, 9.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=.4, wspace=.2)
    panels = [(fig.add_subplot(grid[0, :]), 'mean_norm', 'All 132 tasks: equal weight per task'),
              (fig.add_subplot(grid[1, 0]), 'mean_cls_norm', 'Classification: 90 tasks'),
              (fig.add_subplot(grid[1, 1]), 'mean_rgs_norm', 'Regression: 42 tasks')]
    for axis, field, title in panels:
        for method in methods:
            axis.step(range(1, rounds + 1), curves[method][field][:rounds], where='post',
                      color=base.COLORS[method], linewidth=1.9,
                      linestyle='-.' if method == 'semanticopt' else '--' if method == 'rl_v14' else '-',
                      label=f"{base.LABELS[method]}: {curves[method]['mean_norm'][rounds - 1]:.4f}")
        axis.set(xlim=(1, rounds), ylim=YLIM, xlabel='Actual evaluation attempts', title=title,
                 ylabel='Normalized best-so-far score')
        axis.set_xticks([v for v in [1, 10, 20, 40, 60, 80, 100] if v <= rounds])
        axis.grid(axis='y', alpha=.22)
    panels[0][0].legend(loc='lower right', ncol=3, frameon=False, fontsize=9,
                        title=f'Values at evaluation {rounds}', title_fontsize=9)
    fig.suptitle('ML Test Convergence: Without FSBO Minmax', fontsize=17, y=.975)
    fig.text(.5, .932, f'Seed 1 | {len(methods)} methods | Pooled min-max after dropping worst 20% | y-axis 0.5-1.0',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .018, 'Standalone FSBO minmax and RL-v14 + FSBO minmax + BOLT WS excluded. Original FSBO retained. '
             'Values below 0.5 (early rounds) are off-axis.', ha='center', fontsize=9, color='#555555')
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    destination = OUT if rounds == 100 else OUT / 'round80'
    destination.mkdir(exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'convergence_pooled_drop20pct_seed1_y05.{extension}', dpi=180)
    plt.close(fig)


def main():
    curves = read_curves()
    draw(curves)
    draw(curves, rounds=80)
    for name in ('final_scores.csv', 'convergence_by_trial.csv', 'average_rank_final.csv'):
        shutil.copy2(SOURCE / name, OUT / name)
    with (SOURCE / 'final_scores.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            print(f"| {base.LABELS[row['method']]} | {float(row['mean_norm']):.4f} | {float(row['avg_rank']):.3f} |")


if __name__ == '__main__':
    main()
