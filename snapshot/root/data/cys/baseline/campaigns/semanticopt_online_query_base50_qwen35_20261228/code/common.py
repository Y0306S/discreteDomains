"""Pinned first-cohort SemanticOpt runtime; no trained adapter is permitted."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
QUERY_SOURCE = Path('/root/data/cys/logs/query_train800_author_fixed_20261004')
sys.path.insert(0, str(ROOT / 'services'))
from protocol import atomic, canonical, digest


def load(path):
    return json.loads(Path(path).read_text())


def verify():
    identity = load(ROOT / 'identity.json')
    for name, expected in identity['files'].items():
        if digest(name) != expected:
            raise ValueError('Pinned input changed: ' + name)
    recipe = load(ROOT / 'recipe.json')
    for path, saved in load(ROOT / 'operations/base_weights.json')['weights'].items():
        current = Path(path).stat()
        if current.st_size != saved['size'] or current.st_mtime_ns != saved['mtime_ns']:
            raise ValueError('Base model weight file changed: ' + path)
    assert recipe['query']['adapter'] is None
    assert len(recipe['query']['test']) == 50
    return recipe


def domain_recipe(recipe, domain):
    assert domain == 'query'
    return recipe


def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def status(path, **values):
    atomic(path, dict(at=time.time(), pid=os.getpid(), **values))
