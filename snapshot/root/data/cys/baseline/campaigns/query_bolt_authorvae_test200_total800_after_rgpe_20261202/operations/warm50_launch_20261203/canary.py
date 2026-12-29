"""Run one real warm20 + BOLT10 batch under normal worker and SQL leases."""
import sys
from pathlib import Path
N=Path(__file__).resolve().parent
R=N.parents[1]
sys.path.insert(0,str(R))
from common import *
import campaign_queue as queue
cfg=verify()
host='LLMOptimizer4'
assert socket.gethostname()==queue.HOSTS[host]
assert (R/'HOLD_FOR_WARM50').exists()
spec=next(s for s in cfg['workers'] if s['host']==host)
task=cfg['tasks'][0]
folder=R/'runs'/task
with lock(R/'locks'/f"worker{spec['slot']}.lock"),lock(queue.LEASE_ROOT/f"slot{spec['slot']}.lock"),lock(folder/'task.lock'):
    queue.audit(task)
    queue.database(spec,full=True,place=True)
    with (R/'logs'/(task+'.log')).open('ab',buffering=0) as log:
        child=subprocess.Popen(['taskset','-c',str(spec['optimizer_cpu']),PYTHON,'-u',str(R/'task.py'),task,'--max-rounds','1'],env=environment(spec),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        atomic(N/'canary_process.json',dict(host=host,task=task,pid=child.pid,start_ticks=ticks(child.pid)))
        code=child.wait()
    assert code==0, code
    progress=load(folder/'progress.json')
    assert progress['rows']==60 and progress['attempts']==30
    assert progress['new_warm_evaluations']==20 and progress['bolt_evaluations']==10
    assert progress['completed_rounds']==1
    queue.audit(task)
    atomic(N/'canary_passed.json',dict(passed=True,task=task,progress=progress,recipe_sha256=sha(R/'recipe.json')))
