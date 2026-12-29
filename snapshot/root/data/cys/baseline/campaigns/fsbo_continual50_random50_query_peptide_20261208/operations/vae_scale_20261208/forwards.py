import sys,json,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'code'))
from common import spawn
base=['ssh','-NT','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
command=base[:]
for i in range(24):command+=['-L','127.0.0.1:%d:127.0.0.1:%d'%(27900+i,27300+i)]
d=spawn('query_vae_expansion_gpu_forward',command+['LLMOptimizer3']);print(json.dumps(dict(label='gpu',pid=d['pid'])))
for host in ['LLMOptimizer4','LLMOptimizer5']:
 command=base[:]
 for i in range(24):command+=['-R','127.0.0.1:%d:127.0.0.1:%d'%(28900+i,27900+i)]
 d=spawn('query_vae_expansion_'+host+'_forward',command+[host]);print(json.dumps(dict(label=host,pid=d['pid'])))
