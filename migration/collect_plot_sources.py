#!/usr/bin/env python3
"""Preserve the original convergence plotting sources for all four domains."""
import importlib.util
import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]
REPORTS = Path('/root/reports')
PRIMARY = {
    'query': '/root/reports/query_bolt_vs_our_completed800_20261130/build_report.py',
    'peptide': '/root/reports/peptide_convergence_four_methods_20261117/build_plot.py',
    'ml': '/root/reports/ml_final_convergence_20261113/build.py',
    'taskset': '/root/reports/taskset_convergence_with_base_qwen_20261119/build_plot.py',
}
EXTRA_DIRS = {
    'ml_ckpt32_fsbo_compare120_round80_20261105',
    'ml_rl_v14_final_20261010', 'ml_rl_v14_policy_20261010',
    'peptide_cap4000_graphs_20261119', 'peptide_final_comparison_20261119',
    'peptide_fsbo_completed_comparison_20261118',
    'peptide_online_fsbo_comparison_20261118',
    'peptide_rollback_completed9_20261120',
    'query_peptide_paper_units_20261117',
    'semanticopt_plateau_400_800_20261124',
}


def domains(path):
    name = path.relative_to(REPORTS).parts[0]
    if name.startswith('standardized_'):
        return ['ml', 'taskset', 'query', 'peptide']
    if name.startswith(('query_peptide_', 'render_query_peptide_')):
        return ['query', 'peptide']
    if name.startswith('semanticopt_plateau_'):
        return ['query']
    return [name.split('_', 1)[0]]


def discover():
    selected = set()
    for directory in REPORTS.iterdir():
        if directory.is_dir() and (
            'convergence' in directory.name
            and directory.name.startswith(('ml_', 'taskset_', 'query_', 'peptide_', 'standardized_'))
            or directory.name in EXTRA_DIRS
            or directory.name.startswith('query_bolt_vs_our_completed800_')
        ):
            selected.update(p for p in directory.rglob('*')
                            if p.is_file() and p.suffix in {'.py', '.sh'}
                            and '__pycache__' not in p.parts)
    selected.add(REPORTS/'render_query_peptide_standardized_20261117.py')
    # Preserve report helpers imported through absolute paths, including older
    # versions. Keep originals intact rather than rewriting historical scripts.
    while True:
        before = len(selected)
        for source in list(selected):
            for match in re.findall(r'/root/reports/[A-Za-z0-9_./+-]+\.py', source.read_text()):
                dependency = Path(match)
                if dependency.is_file():
                    selected.add(dependency)
        if len(selected) == before:
            return sorted(selected)


def main():
    spec = importlib.util.spec_from_file_location('plot_collector', REPO/'migration/collect.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    inventory = REPO/'migration/inventory'
    sources = json.loads((inventory/'sources.json').read_text())
    entries = []
    for source in discover():
        collector.copy_file(source)
        record = collector.COPIED[str(source)]
        assert not record['sanitized'], source
        sources[str(source)] = record
        entries.append(dict(source=str(source), snapshot=record['snapshot'],
                            sha256=record['sha256'], domains=domains(source)))
    (inventory/'sources.json').write_text(json.dumps(sources, indent=2, sort_keys=True)+'\n')
    summary = json.loads((inventory/'summary.json').read_text())
    summary.update(files=len(sources), bytes=sum(v['bytes'] for v in sources.values()))
    summary['plotting_sources'] = dict(catalog='plots/catalog.json', scripts=len(entries))
    (inventory/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    catalog = dict(primary_entry_points=PRIMARY, scripts=entries,
                   data_policy='Measured histories, arrays and figures are separate Hugging Face result artifacts; see docs/RESULTS_PUBLICATION.md.')
    (REPO/'plots').mkdir(exist_ok=True)
    (REPO/'plots/catalog.json').write_text(json.dumps(catalog, indent=2)+'\n')
    print(f'Preserved {len(entries)} plotting scripts and report helpers; inventory has {len(sources)} files.')


if __name__ == '__main__':
    main()
