import subprocess,sys,json,time,os
from pathlib import Path
R=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221');sys.path.insert(0,str(R/'code'))
from runtime import ticks,atomic,load,alive
cfg=load(R/'queue/plan.json')
for host in ['Controller','LLMOptimizer4','LLMOptimizer5']:
 label='tunnel_'+host;record=R/'services'/(label+'.process.json');old=load(record)
 if alive(old):
  print(host,'existing live tunnel',old['pid']);continue
 cmd=['ssh','-fNT','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
 flag='-L' if host=='Controller' else '-R'
 offset=0 if host=='Controller' else cfg['hosts'][host]['forward_offset']
 for port in cfg['math_ports']+cfg['vae_ports']:cmd+=[flag,'127.0.0.1:%d:127.0.0.1:%d'%(port+offset,port)]
 destination='LLMOptimizer3' if host=='Controller' else host;cmd.append(destination)
 result=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
 if result.returncode:raise RuntimeError(host+': '+result.stderr)
 pids=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   args=p.joinpath('cmdline').read_bytes().split(b'\x00');args=[a.decode() for a in args if a]
   if args==cmd:pids.append(int(p.name))
  except (OSError,UnicodeDecodeError):pass
 if len(pids)!=1:raise RuntimeError('Cannot identify detached SSH: '+str(pids))
 row=dict(pid=pids[0],start_ticks=ticks(pids[0]),command=cmd,at=time.time(),lifecycle='ssh_fork_detached_no_control_master')
 atomic(record,row);print(host,'restored',row['pid'],flush=True)
