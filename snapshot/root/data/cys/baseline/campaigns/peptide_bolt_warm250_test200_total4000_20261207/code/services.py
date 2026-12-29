"""Start campaign-owned VAE/APEX services and checked SSH forwards."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
PY='/root/data/cys/envs/bolt_clean_venv/bin/python'
def ticks(pid):
    try:
        s=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return s[19] if s[0]!='Z' else None
    except OSError:return None
def spawn(label,cmd,env=None):
    p=ROOT/'services'/(label+'.process.json')
    if p.exists():
        d=json.loads(p.read_text())
        if d['host']==socket.gethostname() and ticks(d['pid'])==d['start_ticks']:return d
    with (ROOT/'services'/(label+'.log')).open('ab') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    d=dict(pid=child.pid,start_ticks=ticks(child.pid),host=socket.gethostname(),at=time.time(),command=cmd)
    p.write_text(json.dumps(d,indent=2)+'\n');return d

if sys.argv[1]=='gpu':
    assert socket.gethostname()=='cs-0b2cd-18deb-server'
    vae=json.loads((ROOT/'recipe.json').read_text())['vae']
    for i in range(4):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        print(json.dumps(spawn('vae_gpu'+str(i),[PY,'-u',str(ROOT/'code/vae_server.py'),'--gpu',str(i),'--cpu',str(i),'--port',str(22760+i),'--vae',vae],env)))
else:
    assert socket.gethostname()=='cs-94bac-0693e-server'
    base=['ssh','-NT','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
    cmd=base[:]
    for p in range(22760,22764):cmd+=['-L','127.0.0.1:%d:127.0.0.1:%d'%(p,p)]
    print(json.dumps(spawn('forward_gpu',cmd+['LLMOptimizer3'])))
    for host in ['LLMOptimizer4','LLMOptimizer5']:
        cmd=base[:]
        for p in range(22760,22764):cmd+=['-R','127.0.0.1:%d:127.0.0.1:%d'%(p+1000,p)]
        print(json.dumps(spawn('forward_'+host,cmd+[host])))
