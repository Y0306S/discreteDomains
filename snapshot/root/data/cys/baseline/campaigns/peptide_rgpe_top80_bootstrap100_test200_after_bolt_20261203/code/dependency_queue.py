"""Five-minute durable dependency gate and resource handoff; no LLM scheduler required."""
import argparse
import os
import socket
import subprocess
from pathlib import Path
import time
import traceback
from runtime import ROOT,PY,load,plan,atomic,alive,lock,spawn,remote,paused,dependency_status,overlap_status,verify_pins


def on_host(host,args,timeout=120):
    spec=plan()['hosts'].get(host,{})
    if spec.get('hostname')==socket.gethostname():
        result=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
        if result.returncode:raise RuntimeError(result.stderr[-2000:]+result.stdout[-2000:])
        return result.stdout
    return remote(host,args,timeout=timeout)


def forwards():
    cfg=plan();ports=cfg['math_ports']+cfg['vae_ports']
    base=['ssh','-NT','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none',
        '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
    command=list(base)
    for port in ports:command+=['-L','127.0.0.1:%d:127.0.0.1:%d'%(port,port)]
    spawn('forward_gpu',command+[cfg['gpu_host']])
    for host in cfg['hosts']:
        if cfg['hosts'][host].get('forward_offset',cfg['forward_offset'])==0:continue
        command=list(base)
        for port in ports:command+=['-R','127.0.0.1:%d:127.0.0.1:%d'%(port+cfg['forward_offset'],port)]
        spawn('forward_'+host,command+[host])


def tick():
    now=time.time();cfg=plan()
    if paused():return dict(at=now,state='paused',reason='Peptide PAUSE or STOP flag present')
    dep=dependency_status()
    overlap=not dep['ready']
    admission=overlap_status() if overlap else dep
    if not admission['ready']:return dict(at=now,state='queued_after_query_bolt',dependency=dep)
    verified=ROOT/'queue'/('overlap_verified.json' if overlap else 'dependency_verified.json')
    if not verified.exists():
        admission=overlap_status(validate=True) if overlap else dependency_status(validate=True)
        if not admission['ready']:raise RuntimeError('Admission changed during validation')
        for host in list(cfg['hosts'])+[cfg['gpu_host']]:
            on_host(host,[PY,str(ROOT/'code/host.py'),'idle'])
        atomic(verified,dict(admission,at=time.time()))
    verify_pins()
    ready=ROOT/'queue/gpu_ready.json'
    remote(cfg['gpu_host'],[PY,str(ROOT/'code/host.py'),'gpu'],timeout=900)
    forwards()
    launches={}
    for host in cfg['hosts']:
        try:
            on_host(host,[PY,str(ROOT/'code/host.py'),'cpu','--host',host],timeout=360)
            launches[host]='dispatcher_started_or_already_running'
        except Exception as exc:launches[host]=repr(exc)
    archives=list((ROOT/'rgpe/runs').glob('*.tar.gz'))
    failed=list((ROOT/'dispatch').glob('*.failed.json'))
    cpu_hosts={}
    for host in cfg['hosts']:
        path=ROOT/'dispatch'/(host+'.status.json')
        if path.exists():
            row=load(path);live=row.get('live',[])
            cpu_hosts[host]=dict(at=row['at'],live=len(live),
                four_core_workers=sum(r.get('cpu_threads',1)==4 for r in live),
                parallel_workers=sum(r.get('cpu_threads',1)>1 for r in live),
                assigned_cores=len({c for r in live for c in r.get('cpus',[r['cpu']])}),
                target_cores=cfg['hosts'][host].get('cpu_budget',cfg['hosts'][host]['max_workers']),
                available_memory_gib=row['available_memory_gib'],admission=row['admission'],
                failed_tasks=list(row.get('failures',{})))
    return dict(at=time.time(),state='complete' if len(archives)==200 else 'running_with_isolated_failures' if failed else 'running_alongside_bolt' if overlap else 'running',
        dependency=dep,overlap=overlap,launches=launches,
        completed=len(archives),total=200,cpu_hosts=cpu_hosts,
        failed_tasks=[p.stem.replace('.failed','') for p in failed])


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    held=lock(ROOT/'queue/scheduler.lock')
    while True:
        started=time.time()
        try:result=tick()
        except Exception:result=dict(at=time.time(),state='waiting_after_error',error=traceback.format_exc())
        receipt=dict(result,interval_seconds=plan()['poll_seconds'],
            mechanism='detached_python_dependency_scheduler',pid=os.getpid(),next_due=started+plan()['poll_seconds'])
        atomic(ROOT/'queue/state.json',receipt)
        loop_path=Path('/root/.codex/loops/peptide-rgpe-after-query-bolt-20261203/state.json')
        if loop_path.exists():
            loop=load(loop_path)
            loop.update(state=result['state'],pid=os.getpid(),last_start=started,
                last_finish=time.time(),last_result=result,next_due=receipt['next_due'])
            atomic(loop_path,loop)
        print(__import__('json').dumps(result),flush=True)
        if a.once or result['state']=='complete' or (ROOT/'STOP').exists():break
        # Short waits allow STOP/PAUSE handling while maintaining the five-minute cadence.
        while time.time()<started+plan()['poll_seconds']:
            if (ROOT/'STOP').exists():return
            time.sleep(min(5,max(.01,started+plan()['poll_seconds']-time.time())))


if __name__=='__main__':main()
