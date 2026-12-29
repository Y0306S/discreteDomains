"""Small process and dependency primitives shared by the deferred launchers."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
PY='/root/data/cys/envs/bolt_clean_venv/bin/python'


def load(path):return json.loads(Path(path).read_text())
def plan():return load(ROOT/'queue/plan.json')


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.%d.tmp'%os.getpid())
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def ticks(pid):
    try:
        fields=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return fields[19] if fields[0]!='Z' else None
    except (OSError,IndexError):return None


def alive(record):return bool(record and ticks(record['pid'])==str(record['start_ticks']))


def lock(path):
    f=Path(path).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f


def paused():return any((ROOT/n).exists() for n in ('PAUSE','STOP'))


def environment():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
        TOKENIZERS_PARALLELISM='false')


def spawn(label,command,env=None):
    record=ROOT/'services'/(label+'.process.json')
    if record.exists() and alive(load(record)):return load(record)
    with (ROOT/'services'/(label+'.log')).open('ab') as log:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,env=env or environment(),start_new_session=True)
    row=dict(pid=child.pid,start_ticks=ticks(child.pid),command=command,at=time.time())
    atomic(record,row);return row


def remote(host,args,timeout=120):
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,
        shlex.join([str(x) for x in args])],capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError(host+': '+result.stderr[-2000:]+result.stdout[-2000:])
    return result.stdout


def dependency_status(validate=False):
    cfg=plan();root=Path(cfg['dependency']);recipe=load(root/'recipe.json')
    if hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest()!=cfg['dependency_recipe_sha256']:
        raise ValueError('Dependency recipe changed')
    tasks=recipe['tasks'];missing=[t for t in tasks if not (root/'runs'/t/'complete.json').exists()]
    if len(tasks)!=200 or len(set(tasks))!=200:raise ValueError('Wrong dependency task inventory')
    evidence=[]
    if validate:
        for task in tasks:
            if task in missing:continue
            p=root/'runs'/task/'complete.json';raw=p.read_bytes();d=json.loads(raw)
            if (d.get('status')!='complete' or len(d['rows'])!=800
                    or d['identity']['recipe_sha256']!=cfg['dependency_recipe_sha256']
                    or d['identity']['task']!=task):raise ValueError('Invalid completion: '+task)
            evidence.append(dict(task=task,sha256=hashlib.sha256(raw).hexdigest()))
    return dict(ready=not missing,completed=200-len(missing),total=200,missing_tasks=missing,evidence=evidence)


def overlap_status(validate=False):
    """Allow only the explicitly protected controller tail, never arbitrary missing tasks."""
    cfg=plan();policy=cfg.get('overlap',{})
    if not policy.get('enabled'):return dict(ready=False,reason='overlap_not_enabled')
    allowed={'LLMOptimizer4','LLMOptimizer5'}
    if 'Controller' in cfg['hosts']:
        spec=cfg['hosts']['Controller']
        cpus=set(spec.get('cpu_ids',[]))
        if (not policy.get('controller_overlap_enabled')
                or not spec.get('preserve_dependency_databases')
                or spec.get('hostname')!=policy['protected_identity']['host']
                or not cpus or cpus & set(policy.get('controller_reserved_cpus',[]))):
            raise RuntimeError('Controller overlap requires explicit protected CPU/database allocation')
        allowed.add('Controller')
    if set(cfg['hosts'])!=allowed:
        raise RuntimeError('Unexpected CPU host in overlap allocation')
    dep=dependency_status(validate=validate)
    if dep['completed']<policy['minimum_completed'] or not set(dep['missing_tasks']).issubset(policy['protected_tasks']):
        return dict(ready=False,reason='dependency_outside_authorized_tail',dependency=dep)
    for task in dep['missing_tasks']:
        identity=load(Path(cfg['dependency'])/'runs'/task/'service_identity.json')
        if any(identity.get(k)!=v for k,v in policy['protected_identity'].items()):
            raise RuntimeError('Protected BOLT task identity changed: '+task)
    return dict(ready=True,dependency=dep,plan_sha256=hashlib.sha256((ROOT/'queue/plan.json').read_bytes()).hexdigest())


def require_gate():
    p=ROOT/'queue/dependency_verified.json'
    if paused():raise RuntimeError('Peptide campaign paused or stopped')
    if p.exists() and load(p).get('ready') and dependency_status()['ready']:return
    p=ROOT/'queue/overlap_verified.json'
    current=overlap_status()
    if not p.exists() or not current['ready']:raise RuntimeError('Dependency gate closed')
    receipt=load(p)
    if not receipt.get('ready') or receipt.get('plan_sha256')!=current['plan_sha256']:
        raise RuntimeError('Overlap authorization changed')


def verify_pins():
    for name,expected in load(ROOT/'pins.json').items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Pinned dependency changed: '+name)
