"""Shared durable state and checked process ownership; Python 3.7 compatible."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TOOLS = '/root/data/cys/llmoptimizer_benchmark/tools'
PY = '/root/data/cys/envs/bolt_clean_venv/bin/python'
MODEL_PY = '/root/data/cys/baseline/envs/bl_fsbo_exact/bin/python'
sys.path.insert(0, TOOLS)

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.%d.tmp' % os.getpid())
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.%d.tmp' % os.getpid())
    with tmp.open('wb') as f:
        pickle.dump(value, f, protocol=4); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)

def load(path):
    with Path(path).open('rb') as f: return pickle.load(f)

@contextlib.contextmanager
def lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); yield

def ticks(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except OSError: return None

def alive(record):
    return ticks(record['pid']) == str(record['start_ticks'])

def spawn(label, command, env=None):
    path = ROOT/'processes'/(label+'.json')
    if path.exists():
        d = read(path)
        if alive(d):
            if d['command'] != command: raise ValueError('Live command changed: '+label)
            return d
    log = ROOT/'logs'/(label+'.log'); log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('ab') as f:
        p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
    d = dict(pid=p.pid, start_ticks=ticks(p.pid), command=command, at=time.time())
    atomic(path, d); return d

def configure(cpus):
    cpus = list(cpus); os.sched_setaffinity(0, set(cpus)); n = str(len(cpus))
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n,
        MKL_NUM_THREADS=n, OPENBLAS_MAIN_FREE='1', OMP_PROC_BIND='close',
        GOMP_CPU_AFFINITY=' '.join(map(str, cpus)), PYTHONDONTWRITEBYTECODE='1')
    import torch
    torch.set_num_threads(len(cpus))
    from threadpoolctl import threadpool_limits
    limit = threadpool_limits(limits=len(cpus))
    bind_threads(cpus)
    return limit

def bind_threads(cpus):
    for t in Path('/proc/self/task').iterdir():
        try: os.sched_setaffinity(int(t.name), set(cpus))
        except ProcessLookupError: pass

def available():
    c = Path('/sys/fs/cgroup'); maximum = (c/'memory.max').read_text().strip()
    stats = dict(x.split() for x in (c/'memory.stat').read_text().splitlines())
    return int(maximum)-int((c/'memory.current').read_text())+int(stats.get('inactive_file',0))

def verify_pins():
    cfg = read(ROOT/'config.json')
    for p, expected in cfg['pins'].items():
        if sha(p) != expected: raise ValueError('Changed dependency: '+p)
    return cfg

def completed(domain, group):
    p = ROOT/domain/('group%d' % group)
    return {f.parent.name:read(f) for f in (p/'runs').glob('*/complete.json')}

def allowed_training(cfg, domain, group):
    """Group is one-based; only preceding groups can enter its training input."""
    return [t for batch in cfg['domains'][domain]['groups'][:group] for t in batch]
