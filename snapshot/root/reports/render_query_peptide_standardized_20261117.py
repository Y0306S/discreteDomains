"""Render single plots with the shared colours and PCHIP helper."""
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

ROOT = Path('/root/reports')
SHARED = ROOT / 'standardized_convergence_20261101/build_plots.py'
spec = importlib.util.spec_from_file_location('shared_convergence', SHARED)
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
METHODS = ['FSBO', 'LOLBO', 'TPE', 'SemanticOPT']
KEYS = dict(zip(METHODS, ['fsbo_minmax', 'lolbo', 'tpe', 'semanticopt']))


def render(domain, peptide_cutoff=1000, peptide_horizon=5000):
    source = ROOT / f'{domain}_convergence_four_methods_20261117'
    horizon = 1000 if domain == 'query' else peptide_horizon
    out = source / f'standardized_{horizon}'
    out.mkdir(exist_ok=True)
    audit = json.loads((source / 'audit.json').read_text())
    with np.load(source / 'per_task_curves.npz', allow_pickle=False) as d:
        tasks = d['tasks'].tolist()
        if domain == 'query':
            curves = {m: d[m].copy()[:, :1001] for m in METHODS}
            normalized = {m: d[m + '_normalized'].copy()[:, :1001] for m in METHODS}
            cutoff = 200
        else:
            curves = {m: d[m + '_by_proposal'].copy()[:, :horizon + 1] for m in METHODS}
            cutoff = peptide_cutoff
            with (source / 'normalization_bounds.csv').open() as f:
                bounds = {r['task']: r for r in csv.DictReader(f)}
            lo = np.asarray([float(bounds[t]['best_mic']) for t in tasks])[:, None]
            hi = np.asarray([float(bounds[t]['worst_retained_mic']) for t in tasks])[:, None]
            assert np.all(hi > lo)
            normalized = {m: np.clip((hi - curves[m]) / (hi - lo), 0, 1) for m in METHODS}
    for arrays in [curves, normalized]:
        sem = arrays['SemanticOPT'][:, :cutoff + 1]
        arrays['SemanticOPT'] = np.pad(sem, ((0, 0), (0, horizon - cutoff)), mode='edge')
        assert arrays['SemanticOPT'].shape == (200, horizon + 1)
        np.testing.assert_array_equal(arrays['SemanticOPT'][:, cutoff:],
            np.repeat(arrays['SemanticOPT'][:, cutoff:cutoff + 1], horizon + 1 - cutoff, axis=1))
    assert all(curves[m].shape == (200, horizon + 1) for m in METHODS)
    means = {m: normalized[m].mean(axis=0) for m in METHODS}
    relative = {m: np.exp(np.log(curves[m] / curves[m][:, :1]).mean(axis=0)) for m in METHODS}
    summed = {m: 1 - curves[m].sum(axis=0) / curves[m][:, 0].sum() for m in METHODS}
    proposal_limits = {}
    for m in METHODS:
        if m == 'SemanticOPT':
            proposal_limits[m] = np.full(200, cutoff)
        elif domain == 'query':
            proposal_limits[m] = np.full(200, 1000)
        else:
            records = {r['task']: r for r in audit['sources'] if r['method'] == m}
            proposal_limits[m] = np.asarray([records[t]['acquisition_proposals'] for t in tasks])
    retained = {m: (np.arange(horizon + 1)[None, :] > proposal_limits[m][:, None]).sum(axis=0) for m in METHODS}
    measurement = 'runtime' if domain == 'query' else 'MIC'
    held_note = (f'SemanticOPT is held at its proposal-{cutoff:,} result through {horizon:,}; carried forward values are not new measurements.'
                 if cutoff < horizon else 'SemanticOPT uses all 1,000 measured proposals (50 × 20 rounds).')
    fallback = audit['semanticopt_random_fallback']
    fallback_total = 40000 if domain == 'query' else 200000
    detail = (f'Original SemanticOPT run: {fallback:,}/{fallback_total:,} random fallback proposals.'
              + ('\nBaselines retain measured incumbents after their proposal or fresh-call limit; recentering costs extra oracle calls.'
                 if domain == 'peptide' else ' SQL caps, seeds, hosts and run dates differ.'))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    plots = [('convergence', means, 'Mean normalized score (higher is better)', (.8, 1.005)),
             ('relative_' + measurement.lower(), relative,
              f'Best {measurement} / initial best (geometric mean; lower is better)', None),
             ('summed_score', summed, f'1 − summed best {measurement} / summed initial best', None)]
    for stem, values, ylabel, ylim in plots:
        fig, ax = plt.subplots(figsize=(12.8, 7.5), facecolor='white')
        for method in METHODS:
            style = shared.STYLE[KEYS[method]]
            # Use the same 50-proposal checkpoints in both domains. Peptide
            # batch outcomes are observations at these endpoints; interpolating
            # artificial per-proposal holds would leave a staircase.
            checkpoints = values[method][::50]
            x, y = shared.interpolate(checkpoints)
            x = (x - 1) * 50
            np.testing.assert_allclose(y[::16], checkpoints, rtol=0, atol=1e-12)
            if method == 'SemanticOPT' and cutoff < horizon:
                np.testing.assert_allclose(y[(cutoff//50)*16:], values[method][cutoff], rtol=0, atol=1e-12)
            label = method
            if domain == 'peptide':
                label = {'FSBO': 'FSBO (frozen VAE)', 'TPE': 'TPE (global)'}.get(method, method)
            ax.plot(x, y, color=style['color'], linestyle='-' if style['transfer'] else ':',
                    linewidth=2.5, label=label)
        if cutoff < horizon:
            ax.plot(cutoff, values['SemanticOPT'][cutoff], 'o', color=shared.STYLE['semanticopt']['color'], ms=5)
        ax.set(xlim=(0, horizon), xlabel='New acquisition proposals per task (initial observations excluded)', ylabel=ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xticks(np.linspace(0, horizon, 6))
        ax.grid(axis='y', alpha=.18)
        ax.legend(frameon=False, ncol=2, loc='best', fontsize=10.5)
        fig.suptitle(f'{domain.capitalize()} convergence', fontsize=20, weight='bold', y=.97)
        fig.text(.5, .905, f'200 held-out tasks · {horizon:,} new proposals · Shared colours and PCHIP through 50-proposal checkpoints',
                 ha='center', fontsize=11, color='#555555')
        fig.text(.5, .035, held_note + '\n' + detail + '\n'
                 'PCHIP preserves the 50-proposal checkpoints; raw per-proposal data retained · Solid: transfer · Dotted: no cross-task transfer',
                 ha='center', fontsize=8.5, color='#555555')
        fig.subplots_adjust(left=.10, right=.975, top=.85, bottom=.20)
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(out / f'{domain}_{stem}.{ext}', dpi=220)
        plt.close(fig)
    with (out / 'convergence.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['method', 'new_proposals', 'mean_normalized_score',
            'geomean_relative_objective', 'summed_score', 'carried_forward', 'tasks_carried_forward'])
        w.writeheader()
        for m in METHODS:
            for n in range(horizon + 1):
                w.writerow(dict(method=m, new_proposals=n, mean_normalized_score=means[m][n],
                    geomean_relative_objective=relative[m][n], summed_score=summed[m][n],
                    carried_forward=bool(retained[m][n]), tasks_carried_forward=int(retained[m][n])))
    np.savez_compressed(out / 'per_task_curves.npz', tasks=tasks,
        **curves, **{m + '_normalized': normalized[m] for m in METHODS})
    notes = [held_note, detail,
        'Both domains use the exact shared STYLE entries and interpolate() PCHIP helper.',
        f'Checkpoints every 50 proposals through {horizon:,} use the same PCHIP smoothing. Interpolation preserves these checkpoint values and monotonicity, and never overshoots adjacent endpoints. Raw per-proposal values remain in the CSV; the smoothed line between checkpoints is a visual interpolation, not new measurements.',
        'Per-task min–max bounds retain the full-source normalization audit: pool feasible/uncensored full measurements, drop slowest floor(20%) for bounds only. Bounds are retrospective.',
        'Peptide x now counts acquisition proposals, including cached proposals; extra recentering oracle calls do not increment this axis. This differs from the earlier fresh-evaluation plots.' if domain == 'peptide' else 'Query x counts charged acquisition proposals, including cache hits.',
        'Both normalized convergence figures display the requested 0.8–1.0 score-axis range; CSV scores retain the full [0,1] range. Source data are read-only.',
    ]
    metadata = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), domain=domain,
        semanticopt_display_cutoff=cutoff, proposal_horizon=horizon, notes=notes,
        actual_proposal_ranges={m: [int(proposal_limits[m].min()), int(proposal_limits[m].max())] for m in METHODS},
        source_audit=str(source / 'audit.json'), source_npz_sha256=hashlib.sha256((source / 'per_task_curves.npz').read_bytes()).hexdigest(),
        style_source=str(SHARED), style_sha256=hashlib.sha256(SHARED.read_bytes()).hexdigest(),
        styles={m: shared.STYLE[KEYS[m]] for m in METHODS},
        endpoints={m: float(means[m][-1]) for m in METHODS})
    (out / 'audit.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (out / 'README.md').write_text(f'# {domain.capitalize()} convergence: standardized {horizon:,}-proposal view\n\n'
        + '\n\n'.join(notes) + '\n\nFiles: normalized convergence, relative objective, summed score (PNG/PDF/SVG), CSV, per-task arrays and audit.\n')
    print(json.dumps(dict(domain=domain, endpoints=metadata['endpoints'], semanticopt_cutoff=cutoff)), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', choices=['query', 'peptide', 'both'], default='both')
    parser.add_argument('--peptide-cutoff', type=int, choices=[200, 1000], default=1000)
    parser.add_argument('--peptide-horizon', type=int, choices=[1000, 5000], default=5000)
    args = parser.parse_args()
    for domain in (['query', 'peptide'] if args.domain == 'both' else [args.domain]):
        render(domain, args.peptide_cutoff, args.peptide_horizon)
