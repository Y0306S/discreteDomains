"""Reproduce a fixed-snapshot, equal-budget checkpoint comparison in seconds and rank."""
import csv
import hashlib
import json
import pickle
import sqlite3
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test20_total800_20261201')
OUT = Path(__file__).resolve().parent
COLORS = {'Author VAE': '#0072B2', 'VAE80 (historical)': '#D43D62'}


def load(path):
    return json.loads(path.read_text())


def curve(rows):
    best = float('inf')
    result = []
    for row in rows:
        if not row['censored']:
            best = min(best, float(row['runtime']))
        result.append(best)
    assert np.isfinite(result[29:]).all()
    return result


def snapshot():
    cfg = load(ROOT / 'recipe.json')
    tasks = []
    for task in cfg['tasks']:
        source = cfg['comparison']['reference_results'][task]
        p = Path(source['completion_path'])
        raw = p.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source['sha256']
        old = json.loads(raw)
        folder = ROOT / 'runs' / task
        complete = (folder / 'complete.json').exists()
        if complete:
            rows = load(folder / 'complete.json')['rows']
        elif (folder / 'runtime.sqlite').exists():
            with sqlite3.connect((folder / 'runtime.sqlite').as_uri() + '?mode=ro', uri=True, timeout=10) as db:
                record = db.execute("SELECT value FROM kv WHERE key='lolbo_state'").fetchone()
                rows = pickle.loads(record[0])['rows'] if record else old['rows'][:30]
        else:
            rows = old['rows'][:30]
        assert [(r['plan'], r['runtime'], r['censored']) for r in rows[:30]] == [(r['plan'], r['runtime'], r['censored']) for r in old['rows'][:30]]
        tasks.append(dict(task=task, complete=complete, committed_observations=len(rows),
            author=curve(rows), vae80=curve(old['rows']), historical_source_sha256=source['sha256']))
    data = dict(at=time.time(), tasks=tasks, author_checkpoint_sha256=cfg['vae_sha256'],
        vae80_checkpoint_sha256=cfg['comparison']['reference_vae_sha256'],
        caveat='Historical control; execution date, database placement/contention, original GP initialization and fallback history differ. Completed cohort is provisional and selected by completion, not final outcomes.')
    (OUT / 'snapshot.json').write_text(json.dumps(data, indent=2) + '\n')
    return data


def smooth(y, width=20):
    total = np.r_[0., np.cumsum(y)]
    hi = np.arange(len(y)) + 1
    lo = np.maximum(0, hi - width)
    return (total[hi] - total[lo]) / (hi - lo)


def main():
    data = load(OUT / 'snapshot.json') if (OUT / 'snapshot.json').exists() else snapshot()
    completed = [r for r in data['tasks'] if r['complete']]
    assert completed
    a = np.asarray([r['author'][29:800] for r in completed])
    b = np.asarray([r['vae80'][29:800] for r in completed])
    ties = np.isclose(a, b, rtol=1e-9, atol=1e-12)
    ra = np.where(ties, 1.5, np.where(a < b, 1., 2.))
    rb = 3. - ra
    final_ties = ties[:, -1]
    summary = dict(completed_queries=len(completed), total_queries=len(data['tasks']),
        completed_cohort=[r['task'] for r in completed], total_observations=800, new_proposals=770,
        author_summed_best_seconds=float(a[:, -1].sum()), vae80_summed_best_seconds=float(b[:, -1].sum()),
        author_runtime_change_percent=float(100 * (a[:, -1].sum() / b[:, -1].sum() - 1)),
        geometric_mean_author_over_vae80=float(np.exp(np.log(a[:, -1] / b[:, -1]).mean())),
        author_wins=int(((a[:, -1] < b[:, -1]) & ~final_ties).sum()),
        vae80_wins=int(((b[:, -1] < a[:, -1]) & ~final_ties).sum()), ties=int(final_ties.sum()),
        author_mean_rank=float(ra[:, -1].mean()), vae80_mean_rank=float(rb[:, -1].mean()),
        caveat=data['caveat'], snapshot_at=data['at'])
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    x = np.arange(771)
    with (OUT / 'convergence.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['new_proposals', 'author_sum_seconds', 'vae80_sum_seconds', 'author_mean_rank', 'vae80_mean_rank'])
        w.writerows(zip(x, a.sum(0), b.sum(0), ra.mean(0), rb.mean(0)))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    for smoothed in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
        for y, rank, label in [(a.sum(0), ra.mean(0), 'Author VAE'), (b.sum(0), rb.mean(0), 'VAE80 (historical)')]:
            for ax, values in zip(axes, [y, rank]):
                ax.plot(x, smooth(values) if smoothed else values, color=COLORS[label], label=label, lw=2)
        for ax in axes:
            ax.set(xlabel='New evaluated proposals (30 shared warm observations excluded)', xlim=(0, 770))
            ax.grid(axis='y', alpha=.2); ax.legend(frameon=False)
        axes[0].set_ylabel('Summed best query runtime (seconds; lower is better)')
        axes[1].set(ylabel='Paired mean rank (lower is better)', ylim=(.95, 2.05))
        fig.suptitle(f'BOLT / LOLBO: author checkpoint versus VAE80 · {len(completed)} completed queries')
        fig.text(.5, .018, 'Provisional completed cohort; historical execution conditions differ.' + (' Same trailing-20 smoothing for both methods.' if smoothed else ' Exact measured best-so-far curves.'), ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .05, 1, .94))
        name = 'convergence_smoothed' if smoothed else 'convergence'
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(OUT / f'{name}.{ext}', dpi=180)
        plt.close(fig)
    per_query = []
    for r in data['tasks']:
        n = r['committed_observations']
        per_query.append(dict(task=r['task'], complete=r['complete'], new_proposals=n-30,
            author_best_seconds=r['author'][-1], vae80_best_same_budget_seconds=r['vae80'][n-1],
            author_over_vae80=r['author'][-1]/r['vae80'][n-1]))
    with (OUT / 'per_query.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per_query[0])); w.writeheader(); w.writerows(per_query)
    fig, ax = plt.subplots(figsize=(10, 7.8))
    y = np.arange(len(per_query))
    ratios = np.asarray([r['author_over_vae80'] for r in per_query])
    ax.barh(y, ratios, color=['#999999' if np.isclose(v, 1., rtol=1e-9, atol=1e-12) else COLORS['Author VAE'] if v < 1 else COLORS['VAE80 (historical)'] for v in ratios], alpha=.85)
    ax.axvline(1, color='#333333', ls='--', lw=1)
    ax.set_yticks(y, [f"{r['task']} · {r['new_proposals']} new" + (' · complete' if r['complete'] else ' · partial' if r['new_proposals'] else ' · not started') for r in per_query])
    ax.invert_yaxis(); ax.set(xlabel='Author-VAE best runtime / VAE80 best runtime at the same budget', title='Current per-query comparison · below 1 favors author VAE')
    ax.grid(axis='x', alpha=.15)
    fig.text(.5, .012, 'Each row uses its own measured budget. Unstarted rows compare shared warm observations only.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .035, 1, 1))
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'per_query_matched_budget.{ext}', dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
