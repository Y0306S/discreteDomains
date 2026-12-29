"""Shared configuration for the queued held-out query RGPE experiment."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
MIG=BASE/'query_bolt_focus_migration_20261127'
BOLT=BASE/'query_bolt30_lolbo_total800_20261123'
OPS=BASE/'query_continuation_operations_20261124'
HYB=BASE/'query_our_fsbo_vae80_test200_20261117'
REFERENCE=BASE/'peptide_rgpe_top80_bootstrap100_test4_20261123'
TOOLS=Path('/root/data/cys/llmoptimizer_benchmark/tools')
TRANSFER=Path('/root/data/logs/query_transfer_train800_20261106_v1')
SOURCE=Path('/root/data/cys/logs/query_train800_author_fixed_20261004')
PYTHON='/root/data/cys/envs/bolt_clean_venv/bin/python'
MODEL_PYTHON='/root/data/cys/baseline/envs/bl_rgpe/bin/python'
HOSTNAMES={'LLMOptimizer3':'cs-0b2cd-18deb-server','LLMOptimizer4':'cs-fa498-8793f-server',
           'LLMOptimizer5':'cs-123f1-07363-server'}

def load(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.%s.tmp'%os.getpid())
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def recipe():return load(ROOT/'recipe.json')
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:handle.close();raise
    return handle

def ticks(pid):
    try:
        fields=Path('/proc/%s/stat'%pid).read_text().rsplit(') ',1)[1].split()
        return fields[19] if fields[0]!='Z' else None
    except (OSError,IndexError):return None

def alive(record):
    return bool(record and record.get('start_ticks') and ticks(record['pid'])==record['start_ticks'])

def environment():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')

def spawn(command,label,env=None):
    path=ROOT/'logs'/(label+'.log');path.parent.mkdir(exist_ok=True)
    with path.open('ab',buffering=0) as stream:
        child=subprocess.Popen(command,env=env or environment(),stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=child.pid,start_ticks=ticks(child.pid),host=socket.gethostname(),
        command=command,log=str(path),at=time.time())
    atomic(ROOT/'processes'/(label+'.json'),record)
    return record

def verify_files():
    cfg=recipe()
    for path,digest in cfg['pinned_files'].items():
        if sha(path)!=digest:raise ValueError('Pinned RGPE dependency changed: '+path)
    return cfg

def bolt_ready(cfg,status=None):
    status=load(BOLT/'status.json',{}) if status is None else status
    if status.get('completed_tasks')!=200 or status.get('total_tasks')!=200:return False
    return all((BOLT/'runs'/task/'complete.json').exists() for task in cfg['tasks'])

def verify_bolt_completion(cfg):
    if sha(BOLT/'recipe.json')!=cfg['bolt_recipe_sha256'] or not bolt_ready(cfg):
        raise RuntimeError('Waiting for all 200 BOLT tasks to complete')
    for task in cfg['tasks']:
        done=load(BOLT/'runs'/task/'complete.json',{})
        if (done.get('status')!='complete' or len(done.get('rows',[]))!=800 or
                done.get('identity',{}).get('recipe_sha256')!=cfg['bolt_recipe_sha256']):
            raise ValueError('BOLT completion record does not match the dependency: '+task)

def status_path(host):return ROOT/'queue'/(host+'.status.json')
