"""Render requested presentation views from the latest audited TaskSet snapshot."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'presentation_y06'
METHODS = ['tpe', 'lolbo', 'rgpe', 'fsbo_minmax', 'orpo_fsbo', 'bolt', 'semanticopt']
LABELS = dict(tpe='TPE', lolbo='LOLBO', rgpe='RGPE', fsbo='FSBO (original)',
              fsbo_minmax='FSBO', orpo_fsbo='ORPO + FSBO', bolt='BOLT', semanticopt='SemanticOPT')
COLORS = dict(tpe='#0072B2', lolbo='#BB6826', rgpe='#8070A7', fsbo='#789A68',
              fsbo_minmax='#009E73', orpo_fsbo='#CE385E', bolt='#6C40BB', semanticopt='#009FB6')
STYLES = dict(tpe='--', lolbo='--', rgpe=':', fsbo=':', fsbo_minmax='--',
              orpo_fsbo='-', bolt='-', semanticopt='-')
LIVE = {'orpo_fsbo', 'bolt', 'semanticopt'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    source = json.loads((ROOT / 'manifest.json').read_text())
    data_path = ROOT / 'common80_per_task.npz'
    assert sha(data_path) == source['output_sha256'][data_path.name]
    assert source['n_tasks'] == 200 and source['common_horizon'] == 80
    with np.load(data_path, allow_pickle=False) as data:
        assert len(set(data['task_ids'])) == 200
        curves = {m: data[m].copy() for m in METHODS}
    for values in curves.values():
        assert values.shape == (200, 80) and np.isfinite(values).all()
        assert np.all(np.diff(values, axis=1) >= -1e-12)
    source_rows = list(csv.DictReader((ROOT / 'convergence.csv').open()))
    rows = []
    for method in METHODS:
        means = curves[method].mean(axis=0)
        expected = sorted((r for r in source_rows if r['method'] == method and int(r['round']) <= 80),
                          key=lambda r: int(r['round']))
        assert len(expected) == 80
        np.testing.assert_allclose(means, [float(r['mean_best_normalized_score']) for r in expected],
                                   rtol=0, atol=1e-12)
        for i, mean in enumerate(means, 1):
            rows.append(dict(method=method, label=LABELS[method], round=i, n_tasks=200,
                             mean_best_normalized_score=float(mean), mean_best_normalized_loss=float(1-mean)))
    with (OUT / 'convergence.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    views = [dict(name='taskset_convergence_round80_score_ymin06', loss=False, ylim=(.6, 1.0)),
             dict(name='taskset_convergence_round80_loss_ymax06', loss=True, ylim=(0, .6))]
    for view in views:
        fig, ax = plt.subplots(figsize=(12.8, 7.4), facecolor='white')
        for method in METHODS:
            values = curves[method].mean(axis=0)
            if view['loss']:
                values = 1-values
            ax.plot(np.arange(1, 81), values, color=COLORS[method], linestyle=STYLES[method],
                    linewidth=2.8 if method in LIVE else 1.8,
                    label=f"{LABELS[method]}  {values[-1]:.3f}")
        ax.set(xlim=(1, 80), ylim=view['ylim'], xlabel='Evaluation attempts per task',
               ylabel=('Mean best normalized validation loss\nLower is better' if view['loss'] else
                       'Mean best normalized validation score\nHigher is better'))
        ax.set_xticks([1, 10, 20, 40, 60, 80])
        ax.grid(axis='y', alpha=.18)
        ax.legend(loc='upper right' if view['loss'] else 'lower right', ncol=3,
                  frameon=False, fontsize=9.5, title=('Loss' if view['loss'] else 'Score')+' at attempt 80',
                  title_fontsize=10)
        fig.suptitle('TaskSet convergence', fontsize=18, weight='bold', y=.965)
        fig.text(.5, .905, 'Same 200 held-out tasks · seed 1 · 1,000 training steps per evaluation',
                 ha='center', color='#555555', fontsize=11)
        fig.text(.5, .04,
            'Equal task weights · first 80 observed attempts · failures retain the previous incumbent.\n'
            'Audited replacement measurements included; same data as the 1 November 22:16 snapshot.',
            ha='center', fontsize=9.5, color='#555555')
        fig.subplots_adjust(left=.105, right=.975, top=.85, bottom=.17)
        assert tuple(ax.get_ylim()) == view['ylim']
        assert len(ax.lines) == 7
        labels = ax.get_legend_handles_labels()[1]
        assert not any('Random' in s or 'minmax' in s or 'original' in s for s in labels)
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(OUT / f"{view['name']}.{ext}", dpi=200)
        plt.close(fig)

    metadata = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        source_snapshot=source['generated_at'], source_manifest_sha256=sha(ROOT/'manifest.json'),
        source_data_sha256=sha(data_path), script_sha256=sha(Path(__file__)),
        n_tasks=200, horizon=80, methods=METHODS, labels=LABELS,
        changes=['Random search omitted', 'FSBO (minmax) displayed as FSBO',
                 'Original FSBO curve omitted',
                 'Score view lower limit 0.6; loss view upper limit 0.6'],
        views=views, validation='All 560 displayed aggregate points reproduce the audited source within 1e-12',
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.png','.pdf','.svg','.csv')})
    (OUT/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (OUT/'README.md').write_text('''# TaskSet convergence presentation update

Uses the latest audited snapshot from 1 November 2026, 22:16 China time: the same 200 held-out tasks, seed 1, first 80 observed attempts. Random Search and FSBO (original) are omitted; FSBO (minmax) is displayed as **FSBO**.

Two views resolve the requested 0.6 axis limit: normalized score with a lower limit of 0.6, and normalized loss with an upper limit of 0.6. Loss equals 1 minus score. Each has PNG, PDF and SVG exports. The 560 displayed aggregate values match the audited snapshot within 1e-12. Data and source hashes are in manifest.json.

The original snapshot's caveats apply: failures consume attempts and retain the previous incumbent, and 11 audited replacement measurements are included. No campaign or raw measurement was changed.

Reproduce: `python3 ../plot_presentation_y06.py` from this directory.
''')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
