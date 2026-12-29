import json
from pathlib import Path
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from supervisor import load,atomic,alive
host=sys.argv[1]
spec=load(ROOT/'allocation.json')['hosts'][host]
assert socket.gethostname()==spec['hostname']
supervisor=load(ROOT/'dispatch'/(host+'.supervisor.json'))
assert alive(supervisor)
status=load(ROOT/'dispatch'/(host+'.status.json'))
live=[]
for d in status['live']:
    if not alive(d):continue
    argv=Path('/proc',str(d['pid']),'cmdline').read_bytes().split(b'\0')
    assert any(str(ROOT/'code'/name).encode() in argv for name in ['task.py','parallel_task.py']) and d['task'].encode() in argv
    for tid in Path('/proc',str(d['pid']),'task').iterdir():
        try:
            __import__('os').sched_setaffinity(int(tid.name),set(d.get('cpus',[d['cpu']])))
            assert set(__import__('os').sched_getaffinity(int(tid.name)))<=set(d.get('cpus',[d['cpu']]))
        except ProcessLookupError:pass
    live.append(dict(task=d['task'],pid=d['pid'],start_ticks=d['start_ticks'],cpu=d['cpu'],cpus=d.get('cpus',[d['cpu']]),cpu_threads=d.get('cpu_threads',1)))
result=dict(at=time.time(),host=host,supervisor_alive=True,actual_live=live,queued=status['queued'],failures=status['failures'],available_memory_gib=status['available_memory_gib'])
atomic(ROOT/'operations'/(host+'.live_audit.json'),result)
print(json.dumps(dict(host=host,actual_live=len(live),queued=result['queued'],failures=result['failures'])))
