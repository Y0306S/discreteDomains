"""Shared durable records for the isolated online BOLT cohorts."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
ORDER = ROOT/'task_order.json'
STATIC_QUERY = ROOT.parent/'query_bolt_authorvae_test200_total800_after_rgpe_20261202'
STATIC_PEPTIDE = ROOT.parent/'peptide_bolt_warm250_test200_total4000_20261207'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def cohort(domain, number=2):
    tasks = json.loads(ORDER.read_text())['domains'][domain]['cohorts'][number-1]
    assert len(tasks) == len(set(tasks)) == 50
    return tasks


def generation_dir(domain, number=2):
    return ROOT/f'cohort{number}'/domain/'generation'


def model_dir(domain, number=2):
    return ROOT/f'round{number-1}'/'training'/f'{domain}_model'


def seed_for(*parts):
    return int(hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()[:15], 16)


def now():
    return time.time()
