import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from supervisor import load,atomic,alive
host=sys.argv[1]
assert socket.gethostname()==load(ROOT/'allocation.json')['hosts'][host]['hostname']
assert (ROOT/'PAUSE').exists()
result=[]
for p in (ROOT/'dispatch').glob('pep_*.process.json'):
    d=load(p)
    if d['host']!=host or not alive(d):continue
    argv=Path('/proc',str(d['pid']),'cmdline').read_bytes().split(b'\0')
    assert str(ROOT/'code/task.py').encode() in argv and d['task'].encode() in argv
    os.kill(d['pid'],signal.SIGTERM)
    result.append(dict(task=d['task'],pid=d['pid'],start_ticks=d['start_ticks'],action='graceful_checkpoint_drain'))
atomic(ROOT/'operations/scale_allcores_20261207'/(host+'.drain.json'),dict(at=time.time(),host=host,workers=result))
print(json.dumps(dict(host=host,draining=len(result))))
