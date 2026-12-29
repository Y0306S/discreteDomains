import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from supervisor import ROOT,PY,load,atomic,ticks,alive
host=sys.argv[1];spec=load(ROOT/'allocation.json')['hosts'][host]
assert socket.gethostname()==spec['hostname']
assert (ROOT/'preflight_passed.json').exists()
assert not (ROOT/'STOP').exists() and not (ROOT/'PAUSE').exists()
p=ROOT/'dispatch'/(host+'.supervisor.json')
if p.exists() and alive(load(p)):
    print(json.dumps(dict(already_running=load(p))));sys.exit(0)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
cmd=[PY,'-u',str(ROOT/'code/supervisor.py'),host]
with (ROOT/'dispatch'/(host+'.supervisor.log')).open('ab') as log:
    child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
row=dict(host=host,hostname=socket.gethostname(),pid=child.pid,start_ticks=ticks(child.pid),command=cmd,at=time.time())
atomic(p,row);print(json.dumps(row))
