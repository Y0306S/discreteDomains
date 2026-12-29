#!/usr/bin/env python3
"""Capture the December protocols without changing or executing live campaigns.

Large inputs and histories are inventoried separately, never copied into Git.
Explicit file references and pinned source files extend the dependency closure.
"""
import argparse
import ast
import datetime as dt
import hashlib
import heapq
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

REPO = Path(__file__).resolve().parents[1]
BASE = Path('/root/data/cys/baseline/campaigns')
CAMPAIGNS = [
    'fsbo_continual50_random50_query_peptide_20261208',
    'bolt_online_cumulative50_qwen35_20261222',
    'semanticopt_online_query_base50_qwen35_20261228',
    'peptide_rgpe_top8_freeze40_candidates500_resume_20261221',
    'peptide_bolt_warm250_test200_total4000_20261207',
    'query_bolt_authorvae_test200_total800_after_rgpe_20261202',
    'query_rgpe_top80_bootstrap100_bao49_total800_test200_20261130',
    'taskset_bolt_semanticopt_test200_20261031',  # imported by online TaskSet
]
SKIP = {
    '.git', '__pycache__', '.cache', '.pytest_cache', 'envs', 'venv', '.venv',
    'site-packages', 'node_modules', 'databases', 'pgdata', 'base', 'global',
    'pg_wal', 'runs', 'results', 'logs', 'telemetry', 'locks', 'processes',
    'claims', 'oracle_receipts', 'random_initialization', 'initializations',
    'initialization', 'prefilter', 'pools', 'model', 'models', 'checkpoints',
    'checkpoint', 'weights', 'wandb', 'tensorboard', 'optimizer', 'corpus',
    'source_snapshot', 'packs', 'cache', 'histories', 'generation', 'generated',
    'data', 'train', 'valid', 'payloads', 'observations', 'trajectories', 'runtimes',
    'requests', 'responses', 'raw', 'shards', 'infrastructure',
}
CODE = {'.py', '.sh', '.bash', '.sql', '.patch', '.diff'}
META = {'.md', '.rst', '.yaml', '.yml', '.toml', '.ini', '.cfg'}
CONFIG_NAMES = re.compile(
    r'(recipe|config|policy|identity|pins|manifest|allocation|task_order|split|'
    r'task_ids|allowed_tasks|placement|requirements|publication|receipt|'
    r'base_weights|prepared|TRAINED|READY|preflight|schema|spec|verification)', re.I)
PRIVATE_NAME = re.compile(r'(token|password|credential|secret|private.key)', re.I)
PATHS = re.compile(r'/root/[A-Za-z0-9_./+@=:-]+')
SECRET = re.compile(r'hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|'
                    r'github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|'
                    r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selected(path):
    if path.is_symlink() or PRIVATE_NAME.search(path.name):
        return path.name.startswith(('test_', 'check_')) and path.suffix == '.py'
    if path.suffix in CODE | META:
        return True
    if path.name.upper() in {'LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'LICENSE.TXT', 'NOTICE.TXT'}:
        return True
    return path.suffix == '.json' and bool(CONFIG_NAMES.search(path.name))


def discover(root):
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith('.')
                         and not d.startswith('checkpoint-')
                         and not (Path(directory) / d).is_symlink())
        for name in sorted(files):
            path = Path(directory) / name
            if selected(path):
                yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-reports', action='store_true')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('source_collector', REPO/'migration/collect.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    inventory = REPO/'migration/inventory'
    previous = json.loads((inventory/'sources.json').read_text())
    committed = subprocess.run(['git', '-C', str(REPO), 'show', 'HEAD:migration/inventory/sources.json'],
                               capture_output=True, text=True)
    baseline = json.loads(committed.stdout) if committed.returncode == 0 else previous
    links = json.loads((inventory/'symlinks.json').read_text())
    roots = [BASE / name for name in CAMPAIGNS]
    if args.include_reports:
        roots.extend(p for p in Path('/root/reports').iterdir()
                     if p.is_dir() and '202612' in p.name
                     and p.name.startswith(('query_', 'peptide_', 'bolt_', 'taskset_', 'semanticopt_', 'fsbo_')))
    pending = set(p for root in roots if root.exists() for p in discover(root))
    # These module directories are imported through sys.path, often with a
    # computed filename rather than an absolute .py literal.
    for root in [Path('/root/data/cys/llmoptimizer_benchmark/tools')]:
        pending.update(root.glob('*.py'))
    queue = list(map(str, pending))
    scheduled = set(queue)
    heapq.heapify(queue)
    def enqueue(path):
        key = str(path)
        if key not in scheduled:
            scheduled.add(key)
            heapq.heappush(queue, key)
    visited, scanned_parents, external, missing, conflicts = set(), set(), {}, set(), []
    while queue:
        source = Path(heapq.heappop(queue))
        key = str(source)
        if key in visited or not source.is_file() or source.is_symlink():
            continue
        visited.add(key)
        if len(visited) % 250 == 0:
            print(f'Reviewed {len(visited)} files; {len(queue)} pending', flush=True)
        if any(x in source.parts for x in ['.ssh', '.codex', '.aws', 'envs', 'site-packages']):
            continue
        if source.stat().st_size > (5 << 20):
            external[key] = dict(reason='large input', bytes=source.stat().st_size)
            continue
        raw = source.read_bytes()
        if b'\0' in raw:
            continue
        text = raw.decode('utf-8')
        if SECRET.search(text):
            raise SystemExit('Credential-shaped value requires review before capture: ' + key)
        # Record symlinks without following large external corpora/models.
        if source.parent not in scanned_parents:
            scanned_parents.add(source.parent)
            for link in source.parent.iterdir():
                if link.is_symlink():
                    links[str(link)] = str(link.resolve())
        collector.copy_file(source)
        if key not in collector.COPIED:
            continue
        record = collector.COPIED[key]
        if key in baseline and baseline[key]['sha256'] != record['sha256']:
            conflicts.append(dict(source=key, previous_sha256=baseline[key]['sha256'],
                                  sha256=record['sha256']))
        for match in PATHS.findall(text):
            dependency = Path(match.rstrip('.:'))
            if dependency.suffix in CODE | META or dependency.suffix == '.json' and CONFIG_NAMES.search(dependency.name):
                if dependency.is_file() and not PRIVATE_NAME.search(dependency.name):
                    enqueue(dependency)
                elif dependency.suffix in CODE:
                    missing.add(str(dependency))
            elif dependency.suffix in {'.pt', '.pth', '.ckpt', '.pkl', '.safetensors', '.sqlite', '.npz', '.json', '.jsonl'} or dependency.name == 'weights':
                external.setdefault(str(dependency), dict(reason='model or measured-data artifact'))
        # Close imports between neighboring modules, including helpers in code/.
        if source.suffix == '.py':
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue  # Preserve historical source; syntax validation reports it.
            for node in ast.walk(tree):
                modules = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                           [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                for module in modules:
                    parts = module.split('.')
                    for parent in [source.parent, source.parent/'code']:
                        target = parent.joinpath(*parts)
                        if target.with_suffix('.py').is_file():
                            enqueue(target.with_suffix('.py'))
                        elif (target/'__init__.py').is_file():
                            for dependency in discover(target):
                                enqueue(dependency)
    previous.update(collector.COPIED)
    (inventory/'sources.json').write_text(json.dumps(previous, indent=2, sort_keys=True)+'\n')
    (inventory/'symlinks.json').write_text(json.dumps(links, indent=2, sort_keys=True)+'\n')
    summary = json.loads((inventory/'summary.json').read_text())
    summary.update(files=len(previous), bytes=sum(r['bytes'] for r in previous.values()),
                   refreshed_at=dt.date.today().isoformat())
    (inventory/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    old_roots = json.loads((inventory/'roots.json').read_text())
    (inventory/'roots.json').write_text(json.dumps(sorted(set(old_roots + list(map(str, roots)))), indent=2)+'\n')
    report = dict(captured_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  campaigns=list(map(str, roots)), captured_sources=sorted(collector.COPIED),
                  changed_existing_sources=conflicts, external_artifacts=external,
                  unresolved_source_literals=sorted(missing), omitted=collector.OMITTED,
                  note='Unresolved literals include remote-only, formatted and historical paths. Artifacts are not copied.')
    (inventory/'online-sources.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(dict(captured=len(collector.COPIED), changed_existing=len(conflicts),
                          external_artifacts=len(external), unresolved_literals=len(missing)), indent=2))


if __name__ == '__main__':
    main()
