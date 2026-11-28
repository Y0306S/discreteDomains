#!/usr/bin/env python3
"""Publish prepared final bundles in size order, with verified resumable receipts."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from hf_models import write_json
from model_catalog import REPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namespace', required=True)
    parser.add_argument('--state', type=Path, default=Path('/root/data/discreteDomains-final-models'))
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    lock = (args.state/'publisher.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    models = json.loads((REPO/'migration/inventory/final-models.json').read_text())['models']
    receipts = args.state/'hf-publication.json'
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1')
    errors = []
    for model in sorted(models, key=lambda m: m['bytes']):
        completed = json.loads(receipts.read_text()) if receipts.exists() else []
        if any(r['id'] == model['id'] and r.get('verified') and
               r['repo_id'] == f"{args.namespace}/discrete-domains-{model['id']}"
               for r in completed):
            continue
        write_json(args.state/'publisher-status.json', dict(
            state='uploading', current=model['id'], pid=os.getpid(),
            updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            verified=len(completed), total=len(models), errors=errors))
        log = args.state/'upload-logs'/f"{model['id']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as stream:
            print(f"UPLOAD {model['id']} {model['bytes']} bytes", flush=True)
            result = subprocess.run([sys.executable, '-u', str(REPO/'migration/hf_models.py'),
                'upload', '--namespace', args.namespace, '--id', model['id'],
                '--stage', str(args.state/'hf'), '--receipts', str(receipts)],
                cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            errors.append(dict(id=model['id'], returncode=result.returncode, log=str(log)))
            print(f"FAILED {model['id']}; see {log}", flush=True)
    completed = json.loads(receipts.read_text()) if receipts.exists() else []
    write_json(args.state/'publisher-status.json', dict(
        state='complete' if len(completed) == len(models) and not errors else 'incomplete',
        verified=len(completed), total=len(models), errors=errors,
        updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
