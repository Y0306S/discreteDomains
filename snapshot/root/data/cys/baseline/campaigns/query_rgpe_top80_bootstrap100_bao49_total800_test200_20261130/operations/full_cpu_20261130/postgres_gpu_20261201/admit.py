"""Admit two new evaluators, then two more after checking measured headroom."""
import pathlib
import subprocess
import sys
import time

OUT = pathlib.Path(__file__).resolve().parent
OP = OUT.parent
ROOT = OP.parents[1]
sys.path[:0] = [str(ROOT), str(OP)]
from common import *
import fleet


def resources():
    root = pathlib.Path('/sys/fs/cgroup')
    cpu = dict((k, int(v)) for k, v in (line.split() for line in (root/'cpu.stat').read_text().splitlines()))
    return dict(at=time.time(), cpu_usec=cpu['usage_usec'],
                memory_bytes=int((root/'memory.current').read_text()),
                memory_limit=int((root/'memory.max').read_text()),
                memory_events=(root/'memory.events').read_text())


def main():
    assert socket.gethostname() == HOSTNAMES['LLMOptimizer3']
    own = lock(OUT/'admission.lock')
    before = resources()
    assert before['memory_limit']-before['memory_bytes'] >= 20*2**30
    fleet.policy()
    ready = OP/'LLMOptimizer3/ready.json'
    completed = load(OUT/'ready.json')
    assert completed and completed['databases']
    atomic(ready, dict(databases=completed['databases'][:1], at=time.time()))
    record = load(OP/'LLMOptimizer3/controller.json')
    if not alive(record):
        with (OUT/'supervisor.log').open('ab', buffering=0) as stream:
            subprocess.Popen([PYTHON,'-u',str(OP/'fleet.py'),'supervise','--host','LLMOptimizer3'],
                             env=environment(),stdin=subprocess.DEVNULL,stdout=stream,
                             stderr=subprocess.STDOUT,start_new_session=True)
    started=time.time()
    while True:
        status=load(OP/'LLMOptimizer3/status.json',{})
        if status.get('live_workers',0)>=1:break
        if time.time()-started>600:raise RuntimeError('First evaluator did not start')
        time.sleep(5)
    admitted=1
    while admitted<4:
        first=resources()
        # Observe a minute of live resources before adding each evaluator.
        for _ in range(12):time.sleep(5)
        after=resources()
        used=(after['cpu_usec']-first['cpu_usec'])/1e6/(after['at']-first['at'])
        headroom=after['memory_limit']-after['memory_bytes']
        completed=load(OUT/'ready.json')
        pending=len(completed['databases'])>admitted
        admit_more=headroom>=16*2**30 and used<24
        if pending and admit_more:
            admitted+=1
            atomic(ready,dict(databases=completed['databases'][:admitted],at=time.time()))
        atomic(OUT/'admission.json',dict(admitted=admitted,
            observed_cpu_cores=used,memory_headroom_GiB=headroom/2**30,
            before=before,after=after,waiting_for_database=not pending,
            reason='Headroom allows next evaluator' if admit_more else 'Hold expansion to preserve headroom',at=time.time()))
        if not admit_more or time.time()-started>1800:break
    own.close()


if __name__=='__main__':main()
