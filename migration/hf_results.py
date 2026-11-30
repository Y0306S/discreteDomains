#!/usr/bin/env python3
"""Capture measured optimization results and publish private, verified archives.

Archives are per-root observations, not an atomic experiment resume boundary.
Live SQLite files use the online backup API. Weights and service credentials
are excluded; historical tarballs contribute only result records.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tarfile
import tempfile

from backup_sqlite import backup
from hf_models import write_json
from model_catalog import REPO, digest

SKIP = {'.git', '.cache', '__pycache__', 'databases', 'scratch', 'envs',
        'venv', '.venv', 'site-packages', 'node_modules', 'wandb',
        'checkpoints', 'saved_models', 'unsloth_compiled_cache', 'services',
        'deps', 'runtime_deps', 'query_deps', 'runtimes', 'inference_deps',
        'manual_dl'}
EXTENSIONS = {'.json', '.jsonl', '.csv', '.tsv', '.txt', '.md', '.log',
              '.png', '.pdf', '.svg', '.npz', '.npy', '.sqlite', '.sqlite3', '.db',
              '.parquet', '.arrow', '.out'}
SECRET = re.compile(r'token|password|credential|secret|private.key|authorized_keys', re.I)
TOKEN = re.compile(rb'(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def selected_roots(scope='query-peptide'):
    roots = json.loads((REPO/'migration/inventory/roots.json').read_text())
    roots = [Path(p) for p in roots if '/campaigns/' in p or p.startswith(
        ('/root/reports/', '/root/data/logs/', '/root/data/cys/logs/'))]
    roots += [Path('/root/data/cys/baseline/campaigns/semanticopt_query_400_pilot800_20261123')]
    original = set(roots)
    prefixes = ('query_', 'peptide_', 'semanticopt_query_', 'semanticopt_peptide_',
                'semanticopt_discrete_', 'semanticopt_eval200_', 'bolt_peptide_',
                'peptide-') if scope.startswith('query-peptide') else (
                'ml_', 'ml48_', 'taskset_', 'bolt_ml_', 'bolt_taskset_',
                'semanticopt_ml_', 'semanticopt_taskset_', 'optformer_ml_',
                'standardized_convergence_', 'bolt_taskset_vs_ml_', 'task_runtime_',
                'qwen_base_', 'qwen_response_')
    selected = set(original) if scope == 'query-peptide' else set()
    for parent in ['/root/data/cys/baseline/campaigns', '/root/data/cys/baseline/artifacts',
                   '/root/data/cys/baseline/logs', '/root/data/logs',
                   '/root/data/cys/logs', '/root/reports']:
        selected.update(p for p in Path(parent).iterdir()
                        if p.is_dir() and p.name.startswith(prefixes))
    if scope == 'ml-taskset':
        benchmark = Path('/root/data/cys/llmoptimizer_benchmark')
        selected.update(p for p in (benchmark/'benchmark_data').iterdir()
                        if p.is_dir() and not p.name.startswith('bolt_peptide_'))
        selected.update(benchmark/p for p in ['history_data', 'reports', 'analysis'])
        selected.add(Path('/root/data/cys/taskset_runs'))
    elif scope == 'query-peptide-supplement':
        selected -= original
    # Nested roots are covered once, using their outer archive's original path.
    return sorted(p for p in selected if not any(q != p and q in p.parents for q in selected))


def add_bytes(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o600
    archive.addfile(info, io.BytesIO(data))


class CapturedStream:
    def __init__(self, stream, scan=False):
        self.stream = stream
        self.hash = hashlib.sha256()
        self.scan = scan
        self.tail = b''

    def read(self, size=-1):
        data = self.stream.read(size)
        self.hash.update(data)
        if self.scan and TOKEN.search(self.tail+data):
            raise RuntimeError('Credential-shaped value in result stream')
        self.tail = data[-128:]
        return data


def capture(root, target):
    """Stream one bounded archive and record every included file and exclusion."""
    manifest = dict(source=str(root), started_at=utc(), files=[], excluded=[],
                    consistency='SQLite backups individually consistent; other files captured independently; no atomic resume claim')
    temporary = target.with_name(target.name+'.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as archive:
        for base, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith('checkpoint-')
                             and not (Path(base)/d).is_symlink())
            for name in sorted(files):
                source = Path(base)/name
                relative = str(source.relative_to(root))
                if source.is_symlink() or SECRET.search(name):
                    manifest['excluded'].append(dict(path=relative, reason='symlink or credential filename'))
                    continue
                # Older experiment wrappers serialize observations as pickle.
                # Copy recognized result records as bytes; never deserialize.
                serialized_results = source.suffix in {'.pkl', '.pickle'} and any(
                    word in name.lower() for word in ['history', 'observation', 'result', 'trajectory', 'record'])
                if source.suffix not in EXTENSIONS and not name.endswith('.tar.gz') and not serialized_results:
                    continue
                if name.endswith('.tar.gz'):
                    # These historical per-task archives contain intermediate
                    # checkpoint.pt as well as observations. Preserve results only.
                    with tarfile.open(source, 'r|gz') as old:
                        for member in old:
                            p = Path(member.name)
                            if not member.isfile() or p.is_absolute() or '..' in p.parts:
                                continue
                            if p.suffix not in {'.json', '.jsonl', '.csv', '.tsv', '.txt', '.log'} or SECRET.search(p.name):
                                continue
                            stream = old.extractfile(member)
                            data = stream.read()
                            if TOKEN.search(data):
                                raise RuntimeError('Credential-shaped value in '+str(source))
                            dest = relative+'.contents/'+str(p)
                            add_bytes(archive, dest, data)
                            manifest['files'].append(dict(path=dest, bytes=len(data),
                                sha256=hashlib.sha256(data).hexdigest(), source_archive=str(source)))
                    continue
                if source.suffix in {'.sqlite', '.sqlite3', '.db'}:
                    # Immutable RGPE source models are preserved in model repos.
                    with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True, timeout=60) as conn:
                        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        model_bank = 'models' in tables and tables <= {'models', 'metadata', 'meta'}
                    if model_bank:
                        manifest['excluded'].append(dict(path=relative, reason='RGPE model bank; separate final-model repository'))
                        continue
                    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                        snapshot = Path(directory)/'snapshot.sqlite'
                        record = backup(source, snapshot)
                        size = snapshot.stat().st_size
                        with snapshot.open('rb') as stream:
                            info = tarfile.TarInfo(relative);info.size=size;info.mode=0o600
                            archive.addfile(info, stream)
                        manifest['files'].append(dict(record, path=relative, bytes=size))
                else:
                    # Stream large histories/features without loading them into RAM.
                    with source.open('rb') as stream:
                        size = os.fstat(stream.fileno()).st_size
                        captured = CapturedStream(stream, source.suffix in {
                            '.json', '.jsonl', '.csv', '.tsv', '.txt', '.md', '.log'})
                        info = tarfile.TarInfo(relative);info.size=size;info.mode=0o600
                        archive.addfile(info, captured)
                    manifest['files'].append(dict(path=relative, bytes=size,
                        sha256=captured.hash.hexdigest(), captured_at=utc()))
        manifest['completed_at'] = utc()
        add_bytes(archive, 'capture-manifest.json', json.dumps(manifest, indent=2).encode())
    temporary.replace(target)
    write_json(target.with_suffix('.manifest.json'), manifest)
    return dict(source=str(root), archive=target.name, bytes=target.stat().st_size,
                sha256=digest(target), files=len(manifest['files']),
                started_at=manifest['started_at'], completed_at=manifest['completed_at'])


def prepare(stage, scope='query-peptide', reports_only=False):
    stage.mkdir(parents=True, exist_ok=True)
    index_path = stage/'results-index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(
        schema_version=1, capture_started_at=utc(), roots=[])
    known = {x['source']: x for x in index['roots']}
    for root in selected_roots(scope):
        if reports_only and not str(root).startswith('/root/reports/'):
            continue
        if str(root) in known:
            continue
        label = root.name+'-'+hashlib.sha256(str(root).encode()).hexdigest()[:8]
        print('CAPTURE', root, flush=True)
        record = capture(root, stage/(label+'.tar.gz'))
        index['roots'].append(record)
        write_json(index_path, index)
    index['capture_completed_at'] = utc()
    index['scope'] = scope
    index['reports_only'] = reports_only
    write_json(index_path, index)
    (stage/'README.md').write_text('---\ntags:\n- discreteDomains\n- optimization\n---\n\n'
        '# Measured optimization results\n\n'
        'Code: https://github.com/Y0306S/discreteDomains .\n\n'
        'Per-campaign histories, trajectories, reports and individually consistent SQLite backups. '
        'Active runs are partial snapshots. Capture times, original paths, file hashes and exclusions '
        'are recorded in results-index.json and each archive manifest. These captures are not atomic '
        'resume checkpoints. Intermediate weights, live PostgreSQL storage, service credentials, '
        'environment binaries and source model banks are excluded. Final models are separate model repositories.\n')


def upload_view(stage, prefix):
    """Expose an isolated prefix to upload_large_folder, which has no prefix option."""
    if not prefix:
        return stage
    if Path(prefix).is_absolute() or '..' in Path(prefix).parts:
        raise ValueError('Use a relative upload prefix')
    view = stage.parent/'upload-view'
    target = view/prefix
    target.mkdir(parents=True, exist_ok=True)
    if not target.resolve().is_relative_to(view.resolve()):
        raise ValueError('Upload prefix escapes isolated view')
    for source in stage.iterdir():
        if not source.is_file() or not (source.name.endswith(('.tar.gz', '.manifest.json'))
                or source.name in {'results-index.json', 'README.md'}):
            continue
        link = target/source.name
        if link.is_symlink():
            if link.resolve() != source.resolve():
                raise ValueError('Upload view points to unexpected payload')
        elif link.exists():
            raise FileExistsError(link)
        else:
            link.symlink_to(source.resolve())
    return view


def upload(stage, repo_id, prefix=''):
    from upload_tuning import configure_multipart
    configure_multipart()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    if prefix:
        prefix_path = Path(prefix)
        if prefix_path.is_absolute() or '..' in prefix_path.parts:
            raise ValueError('Use a relative dataset folder without parent traversal')
        prefix = str(prefix_path).rstrip('/')
    api.whoami()
    api.create_repo(repo_id, repo_type='dataset', private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type='dataset').private:
        raise RuntimeError('Destination must be private')
    index = json.loads((stage/'results-index.json').read_text())
    if not index.get('capture_completed_at'):
        raise RuntimeError('Capture incomplete')
    for item in index['roots']:
        p = stage/item['archive']
        if p.stat().st_size != item['bytes'] or digest(p) != item['sha256']:
            raise RuntimeError('Archive mismatch: '+str(p))
    patterns = ['*.tar.gz', '*.manifest.json', 'results-index.json', 'README.md']
    if sum(item['bytes'] for item in index['roots']) >= 1024**3:
        workers = int(os.environ.get('DISCRETE_HF_RESULT_WORKERS', '8'))
        if not 1 <= workers <= 32:
            raise ValueError('Result upload workers must be between 1 and 32')
        api.upload_large_folder(repo_id=repo_id, repo_type='dataset',
            folder_path=str(upload_view(stage, prefix)),
            allow_patterns=[prefix+'/'+p if prefix else p for p in patterns],
            ignore_patterns=['**/.cache/**'], num_workers=workers, print_report_every=60)
        revision = api.repo_info(repo_id, repo_type='dataset').sha
    else:
        result = api.upload_folder(repo_id=repo_id, repo_type='dataset', folder_path=str(stage),
            path_in_repo=prefix or None, allow_patterns=patterns,
            commit_message='Preserve measured optimization results with capture manifests')
        revision = result.oid
    verify_publication(stage, repo_id, prefix, revision, api)


def verify_publication(stage, repo_id, prefix, revision, api=None):
    """Verify a committed capture without invoking upload or creating commits."""
    from upload_tuning import configure_multipart
    configure_multipart()
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    index = json.loads((stage/'results-index.json').read_text())
    remote = api.repo_info(repo_id, repo_type='dataset', revision=revision, files_metadata=True)
    if not remote.private:
        raise RuntimeError('Expected private dataset publication')
    entries = {f.rfilename: f for f in remote.siblings}
    for item in index['roots']:
        f = entries[(prefix+'/' if prefix else '')+item['archive']]
        if f.size != item['bytes'] or not f.lfs or f.lfs.sha256 != item['sha256']:
            raise RuntimeError('Remote archive mismatch: '+item['archive'])
    from upload_tuning import verify_json_object
    verify_json_object(entries[(prefix+'/' if prefix else '')+'results-index.json'],
                       stage/'results-index.json')
    write_json(stage.parent/'hf-results-publication.json', dict(repo_id=repo_id,
        prefix=prefix,
        revision=revision, verified=True, private=True, archives=len(index['roots']),
        bytes=sum(x['bytes'] for x in index['roots']),
        index_sha256=digest(stage/'results-index.json'), verified_at=utc()))
    print('UPLOADED AND VERIFIED', repo_id, revision, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'upload', 'verify'])
    p.add_argument('--stage', type=Path, default=Path('/root/data/discreteDomains-results/hf'))
    p.add_argument('--repo-id', default='shansoround/discrete-domains-results')
    p.add_argument('--scope', choices=['query-peptide', 'ml-taskset', 'query-peptide-supplement'],
                   default='query-peptide')
    p.add_argument('--reports-only', action='store_true')
    p.add_argument('--prefix', default='')
    p.add_argument('--revision', help='Immutable commit SHA for verification only')
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.stage, a.scope, a.reports_only)
    elif a.action == 'verify':
        if not a.revision or not re.fullmatch(r'[a-f0-9]{40}', a.revision):
            p.error('Verification requires an immutable commit --revision')
        verify_publication(a.stage, a.repo_id, a.prefix, a.revision)
    else:
        upload(a.stage, a.repo_id, a.prefix)


if __name__ == '__main__':
    main()
