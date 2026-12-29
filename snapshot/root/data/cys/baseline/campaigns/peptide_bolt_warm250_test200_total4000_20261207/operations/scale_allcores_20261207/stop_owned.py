import os
from pathlib import Path
import signal
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from supervisor import load,atomic,alive
mode=sys.argv[1];host=socket.gethostname()
assert (ROOT/'PAUSE').exists()
if mode.startswith('LLMOptimizer') and mode!='LLMOptimizer3':
    spec=load(ROOT/'allocation.json')['hosts'][mode]
    assert host==spec['hostname']
    assert not load(ROOT/'dispatch'/(mode+'.status.json'))['live']
    paths=[ROOT/'dispatch'/(mode+'.supervisor.json')]
elif mode=='gpu':
    assert host=='cs-0b2cd-18deb-server'
    paths=list((ROOT/'services').glob('vae_gpu*.process.json'))
elif mode=='forward':
    assert host=='cs-94bac-0693e-server'
    paths=list((ROOT/'services').glob('forward_*.process.json'))
else:raise ValueError(mode)
result=[]
for p in paths:
    d=load(p)
    if not alive(d):continue
    argv=Path('/proc',str(d['pid']),'cmdline').read_bytes().split(b'\0')
    assert [x.decode() for x in argv if x]==d['command']
    os.kill(d['pid'],signal.SIGTERM);result.append(dict(path=str(p),pid=d['pid'],start_ticks=d['start_ticks']))
atomic(ROOT/'operations/scale_allcores_20261207'/(mode+'.stopped.json'),dict(at=time.time(),processes=result))
print(mode,len(result))
