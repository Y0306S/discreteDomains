"""Additional independent SQL workers; no changes to existing task processes."""
import argparse
import fcntl
import sys
from common import *
sys.path.insert(0, str(OPS))
import fleet

def validate(policy):
    if sha(BOLT/'recipe.json') != policy['recipe_sha256']:
        raise RuntimeError('Scientific recipe changed')
    specs=policy['workers']
    if len({s['slot'] for s in specs}) != len(specs) or len({s['db_port'] for s in specs}) != len(specs):
        raise RuntimeError('Duplicate additional slots or databases')
    original=load(ROOT/('placement_cpu5.json' if policy['host']=='LLMOptimizer5' else 'placement.json'))
    if {s['slot'] for s in specs} & {s['slot'] for s in original['workers']}:
        raise RuntimeError('Slot overlaps existing workers')
    cpus=[c for s in specs for c in s['postgres_cpus']+[s['optimizer_cpu']]]
    oldcpus={c for s in original['workers'] for c in s['postgres_cpus']+[s['optimizer_cpu']]}
    if len(cpus)!=len(set(cpus)) or set(cpus)&oldcpus or not set(cpus)<=set(os.sched_getaffinity(0)):
        raise RuntimeError('Invalid additional CPU affinity')
    if not 0<=policy['admitted_workers']<=len(specs):
        raise RuntimeError('Invalid admission count')
    if len(policy['vae_endpoints'])!=8:
        raise RuntimeError('Additional workers require eight dedicated VAEs')

def worker(policy,slot):
    validate(policy)
    fleet.configuration=lambda kind:(policy['workers'],load(BOLT/'recipe.json')['tasks'],{})
    fleet.task_command=lambda kind,spec,task:['taskset','-c',str(spec['optimizer_cpu']),PYTHON,'-u',str(ROOT/'task.py'),task]
    original=fleet.environment
    fleet.environment=lambda kind,spec:dict(original(kind,spec),BOLT_PLACEMENT=str(ROOT/f'scale_{policy["host"]}.json'))
    fleet.slot('bolt',slot)

def supervise(policy):
    host=policy['host'];require_host(host)
    handle=(ROOT/'locks'/f'scale_{host}.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(ROOT/'processes'/f'scale_{host}_supervisor.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),host=host,at=time.time()))
    while not (ROOT/f'STOP_scale_{host}').exists():
        policy=load(ROOT/f'scale_{host}.json');validate(policy)
        tunnel=load(ROOT/'processes'/f'scale_{host}_forward.json')
        if not alive(tunnel):
            tunnel=launch(policy['forward_command'],f'scale_{host}_forward',environment())
        live=[];failures=[];states=[]
        for spec in policy['workers'][:policy['admitted_workers']]:
            label=f'sql{spec["slot"]:02}';record=load(ROOT/'processes'/f'{label}.json')
            if not record and not (BOLT/'PAUSE').exists():
                record=launch([PYTHON,'-u',str(ROOT/'scale_workers.py'),host,'worker','--slot',str(spec['slot'])],label,environment())
            state=load(fleet.statusfile('bolt',spec['slot']),{})
            if alive(record):live.append(dict(slot=spec['slot'],host=host,**record))
            elif record and state.get('status') not in ('idle','paused'):
                failures.append(dict(slot=spec['slot'],host=host,status=state.get('status')))
            states.append(state)
        atomic(ROOT/f'scale_{host}.status.json',dict(host=host,live=len(live),workers=live,states=states,
            admitted_workers=policy['admitted_workers'],capacity=len(policy['workers']),failures=failures,at=time.time()))
        time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=['LLMOptimizer4','LLMOptimizer5']);p.add_argument('role',choices=['worker','supervise']);p.add_argument('--slot',type=int);a=p.parse_args()
    policy=load(ROOT/f'scale_{a.host}.json');require_host(a.host)
    if a.role=='worker':worker(policy,a.slot)
    else:supervise(policy)
