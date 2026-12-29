"""Release the verified warm50 campaign and detach its three owned host queues."""
import shlex
import sys
from pathlib import Path
N=Path(__file__).resolve().parent
R=N.parents[1]
sys.path.insert(0,str(R))
from common import *
import campaign_queue as queue
cfg=verify()
proof=load(N/'canary_passed.json')
assert proof and proof['passed'] and proof['recipe_sha256']==sha(R/'recipe.json')
assert load(N/'preflight_protocol.json')['passed']
assert not (R/'PAUSE').exists() and not (R/'STOP').exists()
queue.validate_dependency(cfg)
(R/'HOLD_FOR_WARM50').unlink(missing_ok=True)
receipts=[]
for host in queue.HOSTS:
    code=f'''import sys,subprocess
from pathlib import Path
sys.path.insert(0,{str(R)!r})
from common import *
host={host!r}
p=ROOT/'hosts'/host/'process.json'
saved=load(p,{{}})
assert not alive(saved),saved
log=ROOT/'logs'/('supervisor_'+host+'.log')
with log.open('ab',buffering=0) as stream:
 child=subprocess.Popen([PYTHON,'-u',str(ROOT/'campaign_queue.py'),'supervise','--host',host],env=environment(),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(host=host,pid=child.pid,start_ticks=ticks(child.pid),status='launched')
 atomic(ROOT/'operations/warm50_launch_20261203'/host/'launch_process.json',receipt)
 print(json.dumps(receipt))
'''
    command=[PYTHON,'-c',code]
    if host!='Controller':command=['ssh','-o','BatchMode=yes',host,shlex.join(command)]
    result=subprocess.run(command,check=True,text=True,capture_output=True)
    receipts.append(json.loads(result.stdout))
atomic(N/'launched.json',dict(recipe_sha256=sha(R/'recipe.json'),hosts=receipts,worker_capacity=96,initial_worker_target=72,total_new_SQL_evaluations=154000))
print(json.dumps(receipts,indent=2))
