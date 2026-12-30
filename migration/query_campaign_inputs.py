#!/usr/bin/env python3
"""Capture and restore exact query BOLT input pools, separately from Git source."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import tarfile

REPO = Path(__file__).resolve().parents[1]
BASE = Path('/root/data/cys/baseline/campaigns')
ONLINE = BASE / 'bolt_online_cumulative50_qwen35_20261222'
RECIPES = {
    'author200': BASE / 'query_bolt_authorvae_test200_total800_after_rgpe_20261202/recipe.json',
    **{f'cohort{i}': ONLINE / f'cohort{i}/query/evaluation/recipe.json' for i in (2, 3, 4)},
}
MANIFEST = REPO / 'migration/inventory/query-campaign-inputs.json'
SECRET = re.compile(rb'hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|'
                    rb'github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|'
                    rb'-----BEGIN [A-Z ]*PRIVATE KEY-----')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def clean_json(raw):
    if SECRET.search(raw):
        raise ValueError('Credential-shaped content in input; publication refused')
    value = json.loads(raw)

    def walk(obj):
        if isinstance(obj, dict):
            for key, item in obj.items():
                if key.lower() in {'token', 'api_key', 'password', 'secret', 'access_token'}:
                    raise ValueError('Credential field in input; publication refused')
                walk(item)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(value)
    return value


def validate_pools(cfg, frozen, extra, services):
    if (cfg['original_warm_start_rows'], cfg['additional_warm_evaluations'],
            cfg['warm_start_rows'], cfg['rounds'], cfg['batch_size'],
            cfg['total_observations']) != (30, 20, 50, 75, 10, 800):
        raise ValueError('Unexpected query initialization/budget')
    if (extra.get('generation_only') is not True or extra.get('evaluated') is not False
            or extra.get('sql_evaluations') != 0
            or extra['original_warm30_pool_sha256'] != cfg['pool_sha256']):
        raise ValueError('Additional starts lack the pinned unevaluated provenance')
    if (services['domain'] != 'ceb_query_runtime' or not services['workers']
            or services['expected_checkpoint_sha256'] != cfg['vae_sha256']
            or set(services) != {'domain', 'workers', 'token_file', 'expected_checkpoint_sha256'}):
        raise ValueError('Unexpected VAE service manifest')
    for task in cfg['tasks']:
        original, additional = frozen['tasks'][task], extra['tasks'][task]
        if len(original) != 30 or len(additional) != 20:
            raise ValueError('Expected exactly 30 measured and 20 additional starts: ' + task)
        seen = set()
        for row in original:
            if not math.isfinite(row['runtime']) or row['runtime'] <= 0:
                raise ValueError('Invalid measured starting runtime: ' + task)
        for row in additional:
            if (row.get('evaluated') is not False or not row.get('validated')
                    or row.get('cross_join') is not False
                    or row.get('source') not in ('trained_warm_start_model', 'random_valid_fallback')):
                raise ValueError('Invalid additional-plan provenance: ' + task)
        for row in original + additional:
            plan = row['plan']
            if not isinstance(plan, list) or not plan or any(type(v) is not int for v in plan):
                raise ValueError('Invalid query plan encoding: ' + task)
            key = tuple(plan)
            if key in seen:
                raise ValueError('Duplicate starting plan: ' + task)
            seen.add(key)


def capture(output):
    """Only explicit recipe inputs; never walk runtime or credential directories."""
    output.mkdir(parents=True, exist_ok=False)
    payloads, campaigns = {}, {}
    for name, path in RECIPES.items():
        raw = path.read_bytes()
        snapshot = REPO / 'snapshot' / path.relative_to('/')
        if snapshot.read_bytes() != raw:
            raise ValueError('Source recipe differs from Git snapshot: ' + name)
        cfg = json.loads(raw)
        for key, digest_key in [('pool_path', 'pool_sha256'),
                                ('additional_pool_path', 'additional_pool_sha256')]:
            if sha(Path(cfg[key]).read_bytes()) != cfg[digest_key]:
                raise ValueError('Pool hash mismatch: ' + key)
        validate_pools(cfg, *[read(cfg[k]) for k in ('pool_path', 'additional_pool_path', 'vae_pool')])
        required = dict(cfg['pinned_files'])
        for absolute, expected in required.items():
            source = Path(absolute)
            data = source.read_bytes()
            if sha(data) != expected:
                raise ValueError('Live pinned input changed: ' + absolute)
            if source.suffix == '.json' and (not (REPO / 'snapshot' / source.relative_to('/')).exists()
                                              or absolute in [cfg['pool_path'], cfg['additional_pool_path'], cfg['vae_pool']]):
                clean_json(data)
                payloads[absolute] = data
        for key in ('pool_path', 'additional_pool_path', 'vae_pool'):
            if cfg[key] not in required:
                raise ValueError('Input was not pinned in recipe: ' + key)
        campaigns[name] = dict(recipe=str(path), recipe_sha256=sha(raw),
            task_count=len(cfg['tasks']), tasks=cfg['tasks'],
            inputs={k: cfg[k] for k in ('pool_path', 'additional_pool_path', 'vae_pool')},
            checkpoint=cfg['vae_checkpoint'], checkpoint_sha256=cfg['vae_sha256'],
            required_pins=required, token_file=read(cfg['vae_pool'])['token_file'])
    archive = output / 'query-campaign-inputs.tar.gz'
    records = []
    with tarfile.open(archive, 'w:gz') as tf:
        for absolute, data in sorted(payloads.items()):
            member = absolute.lstrip('/')
            info = tarfile.TarInfo(member)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tf.addfile(info, io.BytesIO(data))
            records.append(dict(path=absolute, member=member, bytes=len(data), sha256=sha(data)))
    manifest = dict(schema_version=1, campaigns=campaigns, files=records,
        archive=dict(filename=archive.name, bytes=archive.stat().st_size,
                     sha256=sha(archive.read_bytes())),
        excluded=['model weights', 'service token contents', 'database contents', 'runtime journals'],
        scope='Exact saved query BOLT author200 and online cohorts2–4 initialization inputs; no new evaluations.')
    (output / 'manifest.json').write_bytes(encoded(manifest))
    return manifest


def safe_target(destination, absolute):
    p = PurePosixPath(absolute)
    if not p.is_absolute() or '..' in p.parts or not str(p).startswith('/root/data/'):
        raise ValueError('Unexpected destination path')
    target = destination / str(p).lstrip('/')
    if any(parent.is_symlink() for parent in [target, *target.parents]):
        raise ValueError('Symlink in destination path: ' + str(target))
    return target


def verify_catalog(manifest, repo=REPO):
    """Each recipe pin must be in Git, in the bundle, or the named checkpoint."""
    bundled = {r['path']: r for r in manifest['files']}
    for name, item in manifest['campaigns'].items():
        source = repo / 'snapshot' / item['recipe'].lstrip('/')
        if sha(source.read_bytes()) != item['recipe_sha256']:
            raise ValueError('Catalog recipe mismatch: ' + name)
        cfg = read(source)
        if cfg['pinned_files'] != item['required_pins']:
            raise ValueError('Catalog pin list differs from recipe: ' + name)
        for key, path in item['inputs'].items():
            if cfg[key] != path or path not in bundled:
                raise ValueError('Missing bundled query input: ' + name + '/' + key)
        for absolute, expected in item['required_pins'].items():
            if absolute in bundled:
                actual = bundled[absolute]['sha256']
            elif absolute == item['checkpoint']:
                actual = item['checkpoint_sha256']
            else:
                path = repo / 'snapshot' / absolute.lstrip('/')
                if not path.is_file():
                    raise ValueError('Unaccounted query dependency: ' + absolute)
                actual = sha(path.read_bytes())
            if actual != expected:
                raise ValueError('Catalog dependency digest mismatch: ' + absolute)


def restore(manifest, archive, destination, apply=False):
    data = archive.read_bytes()
    if len(data) != manifest['archive']['bytes'] or sha(data) != manifest['archive']['sha256']:
        raise ValueError('Archive digest/size mismatch')
    records = {r['member']: r for r in manifest['files']}
    if len(records) != len(manifest['files']):
        raise ValueError('Duplicate manifest entry')
    pending = []
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
        seen = set()
        for member in tf:
            if member.name not in records or member.name in seen or not member.isfile():
                raise ValueError('Unexpected, duplicate or unsafe archive member')
            record = records[member.name]
            if member.name != record['path'].lstrip('/') or member.size != record['bytes']:
                raise ValueError('Archive member identity mismatch')
            raw = tf.extractfile(member).read()
            if sha(raw) != record['sha256']:
                raise ValueError('Input digest mismatch')
            clean_json(raw)
            target = safe_target(destination, record['path'])
            if target.exists():
                if not target.is_file() or sha(target.read_bytes()) != record['sha256']:
                    raise ValueError('Existing destination differs; refusing overwrite: ' + str(target))
            else:
                pending.append((target, raw))
            seen.add(member.name)
        if seen != set(records):
            raise ValueError('Missing archive input')
    # Complete validation before the first destination mutation.
    if apply:
        for target, raw in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
    return dict(files=len(records), missing=len(pending), applied=apply)


def check(manifest, destination, campaign):
    results = {}
    for name, item in manifest['campaigns'].items():
        if campaign and name != campaign:
            continue
        missing, changed = [], []
        pins = dict(item['required_pins'], **{item['recipe']: item['recipe_sha256']})
        for path, expected in pins.items():
            p = safe_target(destination, path)
            if not p.is_file():
                missing.append(path)
            elif sha(p.read_bytes()) != expected:
                changed.append(path)
        if not missing and not changed:
            cfg = read(safe_target(destination, item['recipe']))
            validate_pools(cfg, *[read(safe_target(destination, cfg[k]))
                                 for k in ('pool_path', 'additional_pool_path', 'vae_pool')])
        token = safe_target(destination, item['token_file'])
        results[name] = dict(pinned_inputs_passed=not missing and not changed,
            missing=missing, changed=changed, token_file_present=token.is_file(),
            live_sql_and_vae_canaries_required=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['capture', 'restore', 'check'])
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--destination', type=Path, default=Path('/'))
    parser.add_argument('--campaign', choices=list(RECIPES))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.command == 'capture':
        if args.output is None:
            parser.error('capture requires --output (outside Git)')
        value = capture(args.output)
        print(json.dumps(dict(files=len(value['files']), archive=value['archive']), indent=2))
        return
    manifest = read(args.manifest)
    verify_catalog(manifest)
    if args.command == 'check':
        result = check(manifest, args.destination, args.campaign)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if all(v['pinned_inputs_passed'] for v in result.values()) else 1)
    archive = args.archive
    if archive is None:
        from huggingface_hub import hf_hub_download
        location = manifest['huggingface']
        archive = Path(hf_hub_download(repo_id=location['repo_id'], repo_type='dataset',
            filename=location['path'], revision=location['revision']))
    print(json.dumps(restore(manifest, archive, args.destination, args.apply), indent=2))


if __name__ == '__main__':
    main()
