"""Fixed disjoint task partitions; isolate a failed task and keep other slots working."""
import argparse
import os
import signal
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
from runtime import ROOT,PY,load,plan,atomic,alive,lock,spawn,environment,paused,require_gate


def memory_available():
    c=Path('/sys/fs/cgroup');limit=c.joinpath('memory.max').read_text().strip()
    if limit=='max':return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    stats=dict(line.split() for line in c.joinpath('memory.stat').read_text().splitlines())
    reclaimable=max(0,int(stats.get('inactive_file',0))-int(stats.get('shmem',0)))
    return int(limit)-int(c.joinpath('memory.current').read_text())+reclaimable


def service_ready(status):
    # errors is a lifetime request counter, not the service's current state.
    # Math services publish ready explicitly; VAE services publish operation stats.
    if 'ready' in status:
        return status['ready'] is True
    return all(key in status for key in ('requests','operations','gpu'))


def healthy(port):
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=3) as response:
            d=__import__('json').load(response)
        return service_ready(d)
    except Exception:return False


def free_slot(cpus, groups, records):
    """Keep a draining worker's old CPU group exclusive during a rolling resize."""
    occupied={c for record in records for c in record.get('cpus',[record['cpu']])}
    return next((cpu for cpu in cpus if not occupied.intersection(groups[cpu])),None)


def admission_floor(spec,cfg,reserved_growth):
    reserve=spec.get('reserve_memory_gib',cfg['reserve_memory_gib'])
    return (reserve+cfg['per_worker_growth_gib'])*2**30+reserved_growth


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);a=p.parse_args()
    cfg=plan();spec=cfg['hosts'][a.host]
    if socket.gethostname()!=spec['hostname']:raise RuntimeError('Wrong host')
    held=lock(ROOT/'dispatch'/(a.host+'.lock'));require_gate()
    recipe=load(ROOT/'rgpe/recipe.json')
    tasks=spec.get('tasks',[t for i,t in enumerate(recipe['allowed_tasks']) if i%2==spec['partition']])
    if not set(tasks)<=set(recipe['allowed_tasks']):raise RuntimeError('Invalid assigned task inventory')
    allocated=spec.get('cpu_ids',sorted(os.sched_getaffinity(0))[:spec.get('cpu_budget',spec['max_workers'])])
    if not set(allocated)<=set(os.sched_getaffinity(0)):raise RuntimeError('Assigned CPU not available')
    cpus=allocated[:spec['max_workers']];live={};done=[];failed={}
    groups={cpu:allocated[i::len(cpus)] for i,cpu in enumerate(cpus)}
    # Reattach recorded task identities after a dispatcher interruption.
    for task in tasks:
        record=ROOT/'dispatch'/(task+'.process.json')
        if record.exists():
            d=load(record)
            if d['host']==a.host and alive(d):live[d['cpu']]=(None,task,d)
    queued=[t for t in tasks if t not in {v[1] for v in live.values()}]
    # Explicitly reviewed checkpoint retries precede untouched queued tasks.
    queued.sort(key=lambda task: not (ROOT/'dispatch'/(task+'.retry.json')).exists())
    admission_cursor=0
    while queued or live:
        for cpu,(proc,task,record) in list(live.items()):
            running=proc.poll() is None if proc is not None else alive(record)
            restart=ROOT/'dispatch'/(task+'.restart.json')
            request=load(restart) if restart.exists() else None
            requested=bool(request and request.get('pid')==record['pid']
                and request.get('start_ticks')==record['start_ticks'])
            if running:
                if requested and not request.get('signal_sent'):
                    os.kill(record['pid'],signal.SIGTERM)
                    atomic(restart,dict(request,signal_sent=time.time()))
                continue
            del live[cpu]
            archive=ROOT/'rgpe/runs'/(task+'.tar.gz')
            if archive.exists() and (proc is None or proc.returncode==0):done.append(task)
            elif requested and (proc is None or proc.returncode==0):
                # Intentional checkpoint-boundary restart; no failure or lost proposals.
                if request.get('yield_to_checkpoint_retries'):
                    queued.append(task)
                    queued.sort(key=lambda task: not (ROOT/'dispatch'/(task+'.retry.json')).exists())
                else:
                    queued.insert(0,task)
                atomic(restart.with_suffix('.done.json'),dict(request,finished=time.time()))
                restart.unlink()
            else:
                row=dict(task=task,host=a.host,exit_code=proc.returncode if proc is not None else None,at=time.time(),
                    reason='Worker exited without verified completion; task isolated, other workers continue')
                failed[task]=row;atomic(ROOT/'dispatch'/(task+'.failed.json'),row)
        reason='ready';available=memory_available()
        reserved_growth=0
        for _,_,record in live.values():
            rss=0
            try:
                pid=record['pid']
                children=Path('/proc',str(pid),'task',str(pid),'children').read_text().split()
                for member in [str(pid)]+children:
                    try:rss+=int(Path('/proc',member,'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                    except OSError:pass
            except OSError:pass
            reserved_growth+=max(0,cfg['per_worker_growth_gib']*2**30-rss)

        if paused():reason='manual_pause_or_stop'
        elif available<admission_floor(spec,cfg,reserved_growth):reason='memory_headroom'
        elif queued and len(live)<len(cpus):
            order=cpus[admission_cursor:]+cpus[:admission_cursor]
            cpu=free_slot(order,groups,[r for _,_,r in live.values()])
            if cpu is None:
                atomic(ROOT/'dispatch'/(a.host+'.status.json'),dict(at=time.time(),host=a.host,
                    max_workers=len(cpus),live=[r for _,t,r in live.values()],queued=len(queued),
                    complete=done,failures=failed,admission='draining_previous_cpu_groups',
                    available_memory_gib=available/2**30))
                time.sleep(5)
                continue
            # A slow service on one slot must not starve other free slots.
            admission_cursor=(cpus.index(cpu)+1)%len(cpus)
            task=queued.pop(0)
            if (ROOT/'rgpe/runs'/(task+'.tar.gz')).exists():done.append(task)
            elif (ROOT/'dispatch'/(task+'.failed.json')).exists():failed[task]=load(ROOT/'dispatch'/(task+'.failed.json'))
            else:
                i=cpus.index(cpu)+spec['partition']*len(cpus)
                offset=spec.get('forward_offset',cfg['forward_offset'])
                math=cfg['math_ports'][i%len(cfg['math_ports'])]+offset;vae=cfg['vae_ports'][i%len(cfg['vae_ports'])]+offset
                if not healthy(math) or not healthy(vae):
                    queued.append(task);reason='waiting_for_assigned_service'
                else:
                    command=[PY,'-u',str(ROOT/'code/launch.py'),'--endpoint','http://127.0.0.1:%d'%math,
                        '--sampling-mode','bootstrap','--num-posterior-samples','100','run-task',
                        '--campaign',str(ROOT/'rgpe'),'--task',task,'--cpu',str(cpu),
                        '--server','http://127.0.0.1:%d'%vae]
                    with (ROOT/'dispatch'/(task+'.log')).open('ab') as log:
                        env=dict(environment(),RGPE_CPUSET=','.join(map(str,groups[cpu])),
                            RGPE_CPU_THREADS=str(len(groups[cpu])))
                        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                            env=env,start_new_session=True)
                    from runtime import ticks
                    record=dict(pid=proc.pid,start_ticks=ticks(proc.pid),host=a.host,cpu=cpu,
                        cpus=groups[cpu],cpu_threads=len(groups[cpu]),task=task,command=command,at=time.time())
                    atomic(ROOT/'dispatch'/(task+'.process.json'),record);live[cpu]=(proc,task,record)
        atomic(ROOT/'dispatch'/(a.host+'.status.json'),dict(at=time.time(),host=a.host,
            max_workers=len(cpus),live=[r for _,t,r in live.values()],queued=len(queued),
            complete=done,failures=failed,admission=reason,available_memory_gib=available/2**30))
        if (ROOT/'STOP').exists():break
        time.sleep(5)


if __name__=='__main__':main()
