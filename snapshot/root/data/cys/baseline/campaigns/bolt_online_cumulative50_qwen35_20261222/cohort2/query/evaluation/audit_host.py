import argparse,json,os,socket,time
from pathlib import Path
from runtime import R,read,ticks,atomic
p=argparse.ArgumentParser();p.add_argument('--host',required=True);a=p.parse_args();snapshot=read(R/'dispatch'/f'{a.host}.json');workers=[]
for row in snapshot['live']:
 pid=row['pid'];owned=ticks(pid)==str(row['start_ticks'])
 try:command=(Path('/proc')/str(pid)/'cmdline').read_bytes();owned=owned and str(R/'runtime.py').encode() in command and row['task'].encode() in command
 except OSError:owned=False
 affinities={}
 if owned:
  for t in (Path('/proc')/str(pid)/'task').iterdir():
   try:affinities[t.name]=sorted(os.sched_getaffinity(int(t.name)))
   except OSError:pass
 row=dict(row,owned=owned,thread_affinities=affinities)
 workers.append(row)
cg=Path('/sys/fs/cgroup');result=dict(host=a.host,hostname=socket.gethostname(),snapshot_age_seconds=time.time()-snapshot['at'],dispatch_status=snapshot['status'],workers=workers,actual_workers=sum(x['owned'] for x in workers),ready_databases=len(list((R/'infrastructure').glob(a.host+'.*.json'))),cpu_quota=(cg/'cpu.max').read_text().strip(),memory_limit=int((cg/'memory.max').read_text()),memory_current=int((cg/'memory.current').read_text()),shm_free_bytes=__import__('shutil').disk_usage('/dev/shm').free,at=time.time())
atomic(R/'operations'/f'{a.host}.live.json',result);print(json.dumps({k:v for k,v in result.items() if k!='workers'}))
