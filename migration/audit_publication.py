#!/usr/bin/env python3
"""Wait for prepared uploads, then reverify all pinned remote publications."""
import argparse
import datetime
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import time

from hf_models import verify_remote, write_json
from upload_tuning import configure_multipart


def read(path):
    return json.loads(Path(path).read_text())


def audit(config):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    api.whoami()
    inventory = read(config['inventory'])['models']
    receipts = {r['id']: r for r in read(config['models_receipt']) if r.get('verified')}
    models = []
    for model in inventory:
        receipt = receipts[model['id']]
        if receipt['repo_id'] != 'shansoround/discrete-domains-'+model['id'] or receipt['bytes'] != model['bytes']:
            raise RuntimeError('Model receipt identity or size mismatch')
        folder = Path(config.get('model_stage', '/root/data/discreteDomains-final-models/hf'))/model['id']
        manifest = read(folder/'payload-manifest.json')
        if manifest['model'] != model:
            raise RuntimeError('Model manifest differs from final inventory')
        info = api.model_info(receipt['repo_id'], revision=receipt['revision'])
        if not info.private:
            raise RuntimeError('Expected private model publication')
        # For small Git files, use a local payload when available; otherwise
        # verify downloaded bytes. Large LFS payloads always use remote SHA256.
        folder_exists = all((folder/f['name']).is_file() for f in manifest['files'])
        verify_remote(api, receipt['repo_id'], receipt['revision'], manifest,
                      folder if folder_exists else None)
        models.append(dict(receipt, payload_manifest_sha256=hashlib.sha256(
            (folder/'payload-manifest.json').read_bytes()).hexdigest()))
        print('AUDITED MODEL', model['id'], flush=True)
    datasets = []
    for job in config['datasets']:
        receipt = read(job['receipt'])
        if not receipt.get('verified') or receipt['repo_id'] != job['repo_id'] or receipt.get('prefix', '') != job.get('prefix', ''):
            raise RuntimeError('Dataset publication receipt mismatch')
        stage = Path(job['stage'])
        index = read(stage/'results-index.json')
        prefix = job.get('prefix', '')
        lead = prefix+'/' if prefix else ''
        downloaded = Path(hf_hub_download(job['repo_id'], lead+'results-index.json',
            repo_type='dataset', revision=receipt['revision']))
        if read(downloaded) != index:
            raise RuntimeError('Dataset remote index mismatch')
        info = api.repo_info(job['repo_id'], repo_type='dataset',
            revision=receipt['revision'], files_metadata=True)
        if not info.private:
            raise RuntimeError('Expected private dataset publication')
        entries = {f.rfilename: f for f in info.siblings}
        for item in index['roots']:
            remote = entries[lead+item['archive']]
            if remote.size != item['bytes'] or not remote.lfs or remote.lfs.sha256 != item['sha256']:
                raise RuntimeError('Dataset remote archive mismatch')
        datasets.append(dict(id=job['id'], **receipt,
            current_index_sha256=hashlib.sha256((stage/'results-index.json').read_bytes()).hexdigest()))
        print('AUDITED DATASET', job['id'], flush=True)
    return dict(verified=True, state='complete', models=models, datasets=datasets,
        verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        verification='Pinned remote model sizes/digests/manifests and dataset archive sizes/SHA256/exact indexes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = read(args.config)
    root = Path(config['supervisor'])
    lock = (root/'completion-audit.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configure_multipart()
    # Hub errors can embed signed URLs; persist only the exception type.
    logging.disable(logging.CRITICAL)
    pid = os.getpid()
    ticks = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    write_json(root/'completion-audit-process.json', dict(pid=pid,
        start_ticks=ticks, host=os.uname().nodename))
    while True:
        try:
            supervisor = read(root/'status.json')
            if supervisor.get('state') != 'complete':
                write_json(root/'completion-audit-status.json', dict(state='waiting_for_uploads', at=time.time()))
            else:
                write_json(root/'completion-audit-status.json', dict(state='verifying_remote_publications', at=time.time()))
                result = audit(config)
                write_json(root/'ALL_UPLOADS_VERIFIED.json', result)
                write_json(root/'completion-audit-status.json', dict(state='complete', at=time.time()))
                print('ALL MODELS AND RESULT COLLECTIONS REMOTELY VERIFIED', flush=True)
                return
        except Exception as exc:
            write_json(root/'completion-audit-status.json', dict(state='retry_wait',
                error_type=type(exc).__name__, at=time.time()))
        time.sleep(300)


if __name__ == '__main__':
    main()
