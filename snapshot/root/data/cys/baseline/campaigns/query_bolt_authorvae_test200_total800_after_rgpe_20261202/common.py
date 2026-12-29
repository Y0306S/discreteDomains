"""Frozen author-VAE BOLT full-test campaign utilities."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OLD = BASE/'query_bolt30_lolbo_total800_20261123'
PYTHON = '/root/data/cys/envs/bolt_clean_venv/bin/python'
HOST = 'cs-0b2cd-18deb-server'


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(value, at=time.time()), indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recipe():
    return load(ROOT/'recipe.json')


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


def ticks(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, IndexError):
        return None


def alive(record):
    return bool(record and record.get('start_ticks') and ticks(record['pid']) == str(record['start_ticks']))


def environment(spec=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED='1', PYTHONDONTWRITEBYTECODE='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if spec:
        env.update(DB_HOST='127.0.0.1', DB_PORT=str(spec['db_port']), DB_NAME='imdb',
                   DB_USER='imdb', DB_PASSWORD='imdb', QUERY_LOLBO_VAE_OFFSET=str(spec['slot']))
    return env


def verify():
    cfg = recipe()
    for path, digest in cfg['pinned_files'].items():
        if sha(path) != digest:
            raise ValueError('Pinned ablation dependency changed: '+path)
    for path, digest in load(ROOT/'operational_pins.json', {}).items():
        if sha(path) != digest:
            raise ValueError('Pinned ablation implementation changed: '+path)
    assert len(cfg['tasks']) == len(set(cfg['tasks'])) == 200
    assert cfg['total_observations'] == 800 and cfg['new_evaluations'] == 750
    assert cfg['rounds'] == 75 and cfg['batch_size'] == 10 and cfg['warm_start_rows'] == 50
    assert cfg['original_warm_start_rows'] == 30 and cfg['additional_warm_evaluations'] == 20
    assert cfg['fresh_evaluations_per_task'] == 770
    assert sha(cfg['additional_pool_path']) == cfg['additional_pool_sha256']
    return cfg


def require_host():
    if socket.gethostname() != HOST:
        raise RuntimeError('Run this ablation on LLMOptimizer3')


def resources():
    cg = Path('/sys/fs/cgroup')
    usage = dict(line.split() for line in (cg/'cpu.stat').read_text().splitlines())
    memory = {key:int(value) for key,value in (line.split() for line in (cg/'memory.stat').read_text().splitlines())}
    # Clean inactive disk cache can be reclaimed; RAM databases and shared buffers cannot.
    clean_disk = max(0, memory['file']-memory['shmem']-memory.get('file_dirty',0)-memory.get('file_writeback',0))
    return dict(at=time.time(), cpu_usec=int(usage['usage_usec']),
                memory_bytes=int((cg/'memory.current').read_text()),
                memory_limit=int((cg/'memory.max').read_text()),
                reclaimable_clean_file_bytes=min(memory['inactive_file'],clean_disk),
                memory_events=(cg/'memory.events').read_text())


def memory_headroom(mem):
    return (mem['memory_limit']-mem['memory_bytes']+mem.get('reclaimable_clean_file_bytes',0))/2**30
