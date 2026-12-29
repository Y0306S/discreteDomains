"""Finite host queue; checked process ownership, disjoint tasks and isolated failures."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
PY='/root/data/cys/envs/bolt_clean_venv/bin/python'
def load(p):return json.loads(Path(p).read_text())
def atomic(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.%d.tmp'%os.getpid());tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def ticks(pid):
    try:
        s=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return s[19] if s[0]!='Z' else None
    except OSError:return None
def alive(d):return ticks(d['pid'])==str(d['start_ticks'])
def memory():
    c=Path('/sys/fs/cgroup');limit=c.joinpath('memory.max').read_text().strip()
    if limit=='max':return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    s=dict(x.split() for x in c.joinpath('memory.stat').read_text().splitlines())
    return int(limit)-int(c.joinpath('memory.current').read_text())+max(0,int(s.get('inactive_file',0))-int(s.get('shmem',0)))
def healthy(port):
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=5) as f:d=json.load(f)
        return 'requests' in d and 'gpu' in d
    except OSError:return False

def main():
    host=sys.argv[1];allocation=load(ROOT/'allocation.json');spec=allocation['hosts'][host]
    assert socket.gethostname()==spec['hostname']
    held=(ROOT/'dispatch'/(host+'.lock')).open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p,sha in allocation['code_sha256'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha,p
    sys.path.insert(0,str(ROOT/'code'));import task as runner
    recipe=runner.verify(ROOT);runner.preflight(ROOT)
    assert set(spec['tasks'])<=set(recipe['allowed_tasks'])
    assert set(spec['cpus'])<=set(os.sched_getaffinity(0))
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    live={};failed={};done=set()
    for task in spec['tasks']:
        p=ROOT/'dispatch'/(task+'.process.json')
        if p.exists():
            row=load(p)
            if row['host']==host and alive(row):live[task]=(None,row)
    queued=[t for t in spec['tasks'] if t not in live]
    while queued or live:
        halt=stopped or (ROOT/'STOP').exists()
        paused=halt or (ROOT/'PAUSE').exists()
        for task,(proc,row) in list(live.items()):
            running=proc.poll() is None if proc else alive(row)
            if running:
                if halt and not row.get('stop_sent'):
                    os.kill(row['pid'],signal.SIGTERM);row['stop_sent']=time.time()
                continue
            del live[task]
            archive=ROOT/'runs'/(task+'.tar.gz')
            if archive.exists():
                try:
                    runner.verify_archive(archive,dict(format=runner.protocol.FORMAT,recipe_sha256=runner.bo.digest(ROOT/'recipe.json'),task=task));done.add(task)
                except Exception as exc:
                    failed[task]=repr(exc);atomic(ROOT/'dispatch'/(task+'.failed.json'),dict(task=task,error=repr(exc),at=time.time()))
            elif not halt:
                failed[task]='Exited without completion; manual audit required'
                atomic(ROOT/'dispatch'/(task+'.failed.json'),dict(task=task,exit_code=proc.returncode if proc else None,error=failed[task],at=time.time()))
        available=memory();reason='ready'
        # Reserve the unallocated portion of a six-GiB growth allowance per live worker.
        growth=0
        for _,row in live.values():
            try:rss=int(Path('/proc',str(row['pid']),'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except OSError:rss=0
            growth+=max(0,6*2**30-rss)
        if paused:reason='paused_or_stopping'
        elif available < (spec['reserve_gib']+6)*2**30+growth:reason='memory_headroom'
        elif queued and len(live)<spec['max_workers']:
            task=queued.pop(0);archive=ROOT/'runs'/(task+'.tar.gz')
            if archive.exists():
                runner.verify_archive(archive,dict(format=runner.protocol.FORMAT,recipe_sha256=runner.bo.digest(ROOT/'recipe.json'),task=task));done.add(task)
            elif (ROOT/'dispatch'/(task+'.failed.json')).exists():failed[task]='Previously failed; manual audit required'
            else:
                occupied={c for _,record in live.values() for c in record.get('cpus',[record['cpu']])}
                group=next(g for g in spec['cpu_groups'] if not occupied.intersection(g))
                cpu=group[0];port=spec['ports'][spec['cpu_groups'].index(group)%len(spec['ports'])]
                if not healthy(port):queued.insert(0,task);reason='waiting_for_service'
                else:
                    command=[PY,'-u',str(ROOT/'code/parallel_task.py'),'--campaign',str(ROOT),'--task',task,'--cpus',','.join(map(str,group)),'--server','http://127.0.0.1:%d'%port,'--launch']
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(len(group)),OPENBLAS_NUM_THREADS=str(len(group)),MKL_NUM_THREADS=str(len(group)),PYTHONDONTWRITEBYTECODE='1')
                    with (ROOT/'dispatch'/(task+'.log')).open('ab') as f:
                        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    row=dict(host=host,task=task,cpu=cpu,cpus=group,cpu_threads=len(group),pid=proc.pid,start_ticks=ticks(proc.pid),at=time.time(),command=command)
                    atomic(ROOT/'dispatch'/(task+'.process.json'),row);live[task]=(proc,row)
        atomic(ROOT/'dispatch'/(host+'.status.json'),dict(at=time.time(),host=host,state='stopping' if halt else 'running' if live or queued else 'finished',live=[r for _,r in live.values()],queued=len(queued),complete=sorted(done),failures=failed,admission=reason,available_memory_gib=available/2**30))
        if halt and not live:break
        time.sleep(5)

if __name__=='__main__':main()
