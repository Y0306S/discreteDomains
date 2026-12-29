from pathlib import Path
import json,sys,time,os
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,atomic,ticks,available
host=sys.argv[1];record=read(r/'processes'/(host+'_queue.json'));assert ticks(record['pid'])==str(record['start_ticks'])
d=read(r/'dispatch'/(host+'.json'));actual=[];threads=[];assigned=[]
for p in (r/'query/group1/runs').glob('*/process.json'):
 w=read(p)
 if w['host']!=host or ticks(w['pid'])!=str(w['start_ticks']):continue
 cmd=Path('/proc',str(w['pid']),'cmdline').read_bytes().decode().split('\0');assert str(r/'code/worker.py') in cmd
 affinity=os.sched_getaffinity(w['pid']);assert affinity==set(w['cpu_group']),(w['pid'],affinity,w['cpu_group'])
 threadgroups=[]
 for t in Path('/proc',str(w['pid']),'task').iterdir():
  try:
   a=os.sched_getaffinity(int(t.name));assert a<=set(w['cpu_group']);threadgroups.append(sorted(a))
  except ProcessLookupError:pass
 actual.append(dict(task=w['task'],pid=w['pid'],start_ticks=w['start_ticks'],cpus=sorted(affinity),threads=len(threadgroups)))
 assigned.extend(affinity)
def usage():
 return int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
a=usage();t=time.monotonic();time.sleep(3);used=(usage()-a)/1e6/(time.monotonic()-t)
result=dict(host=host,at=time.time(),queue_pid=record['pid'],queue_start_ticks=record['start_ticks'],workers=actual,
 assigned_optimizer_cores=len(set(assigned)),sample_busy_host_cores=used,available_gib=available()/2**30,dispatch_age_seconds=time.time()-d['at'])
atomic(r/'operations'/(host+'.live.json'),result)
print(json.dumps(dict(host=host,workers=len(actual),assigned_optimizer_cores=len(set(assigned)),sample_busy_host_cores=round(used,2))))
