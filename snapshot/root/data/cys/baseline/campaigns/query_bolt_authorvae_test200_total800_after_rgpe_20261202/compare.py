"""Read-only matched-budget author-VAE versus historical VAE80 comparison."""
import csv
import math
import numpy as np
from common import *


def trajectory(rows):
    best = float('inf')
    result = []
    for row in rows:
        value = float(row['runtime'])
        assert math.isfinite(value) and value > 0
        if not row['censored']:
            best = min(best, value)
        result.append(best)
    assert np.isfinite(result[29:]).all()
    return np.asarray(result)


def warm(rows):
    return [(r['plan'], r['runtime'], r['censored']) for r in rows[:30]]


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    import pickle
    import sqlite3
    cfg = verify()
    reference = cfg['comparison']['reference_results']
    pool = load(cfg['pool_path'])['tasks']
    per_task, measured, recorded = [], {}, []
    for task in cfg['tasks']:
        source = reference[task]
        assert sha(source['completion_path']) == source['sha256']
        old = load(source['completion_path'])
        assert len(old['rows']) == 800 and old['attempts'] == 770
        old_curve = trajectory(old['rows'])
        assert warm(old['rows']) == warm(pool[task])
        folder = ROOT/'runs'/task
        state = None
        path = folder/'runtime.sqlite'
        if path.exists():
            with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=10) as db:
                raw = db.execute("SELECT value FROM kv WHERE key IN ('lolbo_state','warm50_state') ORDER BY CASE key WHEN 'lolbo_state' THEN 0 ELSE 1 END LIMIT 1").fetchone()
                if raw:
                    state = pickle.loads(raw[0])
        rows = state['rows'] if state else pool[task]
        assert warm(rows) == warm(old['rows'])
        curve = trajectory(rows)
        n = len(curve)
        assert 30 <= n <= 800
        measured[task] = (curve, old_curve)
        complete = (folder/'complete.json').exists()
        fallback = load(folder/'random_feasible_provenance.json', {}).get('rounds', {})
        fallback_count = sum(v['random_count'] for v in fallback.values())
        segment = load(folder/'execution_segment.json', {})
        per_task.append(dict(task=task, author_total_observations=n, author_complete=complete,
            author_best_seconds=float(curve[-1]), vae80_best_at_same_budget=float(old_curve[n-1]),
            vae80_best_at800=float(old_curve[-1]), author_over_vae80_same_budget=float(curve[-1]/old_curve[n-1]),
            author_random_fallback_proposals=fallback_count,
            author_last_execution_segment_hours=segment.get('wall_seconds', 0)/3600))
    common = min(len(a) for a, b in measured.values())
    current_a = np.asarray([a[:common] for a, b in measured.values()])
    current_b = np.asarray([b[:common] for a, b in measured.values()])
    equal = np.isclose(current_a, current_b, rtol=1e-9, atol=1e-12)
    rank_a = np.where(equal, 1.5, np.where(current_a < current_b, 1., 2.))
    rank_b = np.where(equal, 1.5, np.where(current_b < current_a, 1., 2.))
    for budget in range(30, common+1):
        i = budget-1
        recorded.append(dict(total_observations=budget, tasks=len(cfg['tasks']),
            author_summed_best_seconds=float(current_a[:, i].sum()),
            vae80_summed_best_seconds=float(current_b[:, i].sum()),
            author_mean_rank=float(rank_a[:, i].mean()), vae80_mean_rank=float(rank_b[:, i].mean())))
    completed = [r for r in per_task if r['author_complete']]
    report = dict(status='complete' if len(completed) == len(cfg['tasks']) else 'partial',
        tasks=cfg['tasks'], completed_tasks=len(completed), total_tasks=len(cfg['tasks']),
        author_total_new_evaluations=sum(load(ROOT/'runs'/t/'progress.json', {}).get('attempts', 0) for t in cfg['tasks']),
        target_new_evaluations=154000, common_observed_total_budget=common,
        author_checkpoint_sha256=cfg['vae_sha256'],
        vae80_checkpoint_sha256=cfg['comparison']['reference_vae_sha256'],
        warm_starts_exactly_equal=False, shared_first30_exactly_equal=True,
        author_warm_observations=50, historical_warm_observations=30,
        meaningful_worsening_threshold='Descriptive: 10% higher geometric-mean author/VAE80 runtime across the all 200 held-out tasks. Not a causal/statistical proof.',
        caveats=[cfg['comparison']['interpretation'],
            'One optimizer run per method/query; saved VAE80 control was not rerun contemporaneously.',
            'No result-based task selection, no partial-to-final extrapolation, no censored target improvements.',
            'Random fallback is latent-first and bounded; counts disclosed. Original VAE80 amendment only affected nine exhausted queries.',
            'Common-cohort curves stop at the minimum actually committed budget across all 200 tasks.'])
    if len(completed) == len(cfg['tasks']):
        a = np.asarray([r['author_best_seconds'] for r in per_task])
        b = np.asarray([r['vae80_best_at800'] for r in per_task])
        ties = np.isclose(a, b, rtol=1e-9, atol=1e-12)
        logs = np.log(a/b)
        samples = np.random.default_rng(20261201).choice(logs, (10000, len(cfg['tasks'])), replace=True).mean(1)
        report['final'] = dict(author_summed_best_seconds=float(a.sum()), vae80_summed_best_seconds=float(b.sum()),
            summed_runtime_change_percent=100*float(a.sum()/b.sum()-1),
            geometric_mean_author_over_vae80=float(np.exp(logs.mean())),
            descriptive_query_bootstrap95_interval=np.exp(np.quantile(samples, [.025, .975])).tolist(),
            median_author_over_vae80=float(np.median(a/b)),
            author_wins=int(((a < b) & ~ties).sum()), vae80_wins=int(((b < a) & ~ties).sum()), ties=int(ties.sum()),
            author_average_rank=float(rank_a[:, -1].mean()), vae80_average_rank=float(rank_b[:, -1].mean()),
            author_random_fallback_proposals=sum(r['author_random_fallback_proposals'] for r in per_task))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        x = np.arange(30, 801)
        for values, ranks, label, color in [(current_a, rank_a, 'Author VAE', '#0072B2'),
                                            (current_b, rank_b, 'VAE80 (historical)', '#D43D62')]:
            axes[0].step(x, values[:, 29:].sum(0), where='post', color=color, label=label)
            axes[1].step(x, ranks[:, 29:].mean(0), where='post', color=color, label=label)
        for ax in axes:
            ax.set(xlim=(30, 800), xlabel='Total observations per query (30 shared warm starts included)')
            ax.legend(frameon=False)
            ax.grid(axis='y', alpha=.2)
        axes[0].set(ylabel='Summed best query runtime (seconds)')
        axes[1].set(ylabel='Paired mean rank (lower is better)', ylim=(.95, 2.05))
        fig.suptitle('BOLT / LOLBO protocol comparison · 200 held-out queries')
        fig.text(.5, .01, 'Shared first30; author warm50 vs historical warm30. Both800 total. VAE and initialization differ.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, .95))
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(ROOT/'reports'/f'author_vs_vae80.{ext}', dpi=200)
        plt.close(fig)
        np.savez_compressed(ROOT/'reports/curves.npz', tasks=np.asarray(cfg['tasks']), author=current_a,
                            vae80=current_b, author_rank=rank_a, vae80_rank=rank_b)
    write_csv(ROOT/'reports/per_query.csv', per_task)
    write_csv(ROOT/'reports/convergence.csv', recorded)
    atomic(ROOT/'reports/summary.json', report)
    print(json.dumps(dict(status=report['status'], completed=len(completed), common_budget=common,
                         final=report.get('final')), indent=2), flush=True)


if __name__ == '__main__':
    main()
