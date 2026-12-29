"""Prepare and launch only this campaign's services or CPU dispatcher."""
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request
from runtime import ROOT,PY,load,plan,atomic,alive,lock,spawn,environment,require_gate,verify_pins


def assert_no_dependency_task(allow_protected=False):
    dep=plan()['dependency'].encode()
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().split(b'\0')
        except OSError:continue
        if any(dep in a and a.endswith(b'/task.py') for a in args):
            if allow_protected:
                policy=plan()['overlap']
                task_args=[a.decode() for a in args]
                script_index=next(i for i,a in enumerate(args)
                    if dep in a and a.endswith(b'/task.py'))
                if (socket.gethostname()==policy['protected_identity']['host']
                        and len(task_args)>script_index+1
                        and task_args[script_index+1] in policy['protected_tasks']):
                    continue
            raise RuntimeError('A BOLT task is still draining')


def release_databases(host):
    """Stop idle, leased BOLT PostgreSQL processes; retain all data directories."""
    dep=Path(plan()['dependency']);cfg=load(dep/'recipe.json');records=[]
    pg=Path('/root/data/cys/envs/pg16/bin')
    for spec in cfg['workers']:
        if spec['host']!=host:continue
        try:
            lease=lock(dep.parent/'query_bolt30_lolbo_total800_20261123/services'/('slot%d.lock'%spec['slot']))
        except BlockingIOError:
            records.append(dict(slot=spec['slot'],status='leased_by_another_worker'));continue
        try:
            data=Path(spec['pgdata']);pidfile=data/'postmaster.pid'
            if not pidfile.exists():continue
            pid=int(pidfile.read_text().splitlines()[0]);cmd=Path('/proc',str(pid),'cmdline')
            if not cmd.exists():continue
            args=cmd.read_bytes().split(b'\0')
            if not args[0].endswith(b'/postgres') or str(data).encode() not in args:
                raise RuntimeError('PostgreSQL process identity mismatch')
            env=dict(os.environ,PGPASSWORD='imdb',PGCONNECT_TIMEOUT='5')
            result=subprocess.run([str(pg/'psql'),'-h','127.0.0.1','-p',str(spec['db_port']),
                '-U','imdb','-d','imdb','-Atc',
                "SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()"],
                capture_output=True,text=True,timeout=15,env=env)
            if result.returncode or result.stdout.strip()!='0':
                records.append(dict(slot=spec['slot'],status='retained_unverified_or_in_use'));continue
            result=subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups',
                str(pg/'pg_ctl'),'-D',str(data),'-m','fast','-w','-t','30','stop'],
                capture_output=True,text=True,timeout=40)
            records.append(dict(slot=spec['slot'],status='stopped' if result.returncode==0 else 'stop_failed',
                pgdata=str(data),pid=pid,returncode=result.returncode))
        except Exception as exc:
            records.append(dict(slot=spec['slot'],status='error',error=repr(exc)))
        finally:lease.close()
    atomic(ROOT/'queue'/('database_release_'+host+'.json'),dict(at=time.time(),records=records))


def retire_extra_query_vae():
    """Release only the 24 extra author-VAE processes with recorded PID identities."""
    dep=Path(plan()['dependency']);folder=dep/'operations/scale80_20261202/LLMOptimizer3'
    results=[]
    for i in range(24,48):
        p=folder/('vae%d.json'%i)
        if not p.exists():continue
        row=load(p)
        if not alive(row):continue
        actual=Path('/proc',str(row['pid']),'cmdline').read_bytes().split(b'\0')
        actual=[x.decode() for x in actual if x]
        if actual!=row['command'] or '--port' not in actual or actual[actual.index('--port')+1]!=str(23300+i):
            raise RuntimeError('Cannot verify extra query VAE ownership')
        if int(actual[actual.index('--port')+1]) in plan().get('overlap',{}).get('protected_native_ports',[]):
            raise RuntimeError('Cannot retire a protected BOLT VAE service')
        os.kill(row['pid'],signal.SIGTERM)
        results.append(dict(index=i,pid=row['pid'],start_ticks=row['start_ticks']))
    deadline=time.monotonic()+30
    while any(alive(row) for row in results) and time.monotonic()<deadline:time.sleep(.2)
    if any(alive(row) for row in results):raise RuntimeError('Extra query services did not drain')
    atomic(ROOT/'queue/extra_query_vae_released.json',dict(at=time.time(),processes=results))


def health(port):
    with urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=5) as response:
        return __import__('json').load(response)


def gpu():
    if socket.gethostname()!=plan()['gpu_hostname']:raise RuntimeError('Wrong GPU host')
    require_gate();verify_pins();assert_no_dependency_task()
    retire_extra_query_vae()
    cpus=sorted(os.sched_getaffinity(0));ports=plan()['math_ports']+plan()['vae_ports']
    for i,port in enumerate(ports):
        name='gpu_'+str(port);record=ROOT/'services'/(name+'.process.json')
        if record.exists() and alive(load(record)):continue
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Unowned listener: '+str(port))
        cpu=cpus[i%len(cpus)]
        if i<4:
            command=[PY,'-u',str(ROOT/'code/math_service.py'),'--port',str(port),'--cpu',str(cpu),
                '--token-file',str(ROOT/'services/token')]
            env=dict(environment(),CUDA_VISIBLE_DEVICES=str(i))
        else:
            command=[PY,'-u',str(ROOT.parent/'peptide_rgpe_screen200_test200_20261119/code/vae_server.py'),
                '--gpu',str(i),'--cpu',str(cpu),'--port',str(port),'--vae',load(ROOT/'rgpe/recipe.json')['vae'],
                '--gpu-memory-fraction','.20','--max-weight-banks','64','--skip-identical-weights','--http-keepalive']
            env=environment()
        spawn(name,command,env)
    deadline=time.monotonic()+600;last={}
    while time.monotonic()<deadline:
        for port in ports:
            try:last[str(port)]=health(port)
            except Exception:pass
        if len(last)==len(ports):
            atomic(ROOT/'queue/gpu_ready.json',dict(at=time.time(),services=last));return
        for port in ports:
            if not alive(load(ROOT/'services'/('gpu_'+str(port)+'.process.json'))):
                raise RuntimeError('New peptide service exited: '+str(port))
        time.sleep(3)
    raise RuntimeError('Timed out waiting for peptide service health')


def cpu(host):
    if socket.gethostname()!=plan()['hosts'][host]['hostname']:raise RuntimeError('Wrong CPU host')
    require_gate();verify_pins()
    preserve=plan()['hosts'][host].get('preserve_dependency_databases',False)
    assert_no_dependency_task(allow_protected=preserve)
    record=ROOT/'services'/('dispatcher_'+host+'.process.json')
    if record.exists() and alive(load(record)):return
    if not preserve:release_databases(host)
    spawn('dispatcher_'+host,[PY,'-u',str(ROOT/'code/dispatch.py'),'--host',host])


def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['gpu','cpu','idle'])
    p.add_argument('--host');a=p.parse_args()
    if a.role=='idle':
        assert_no_dependency_task();print('idle');return
    if a.role=='gpu':gpu()
    else:cpu(a.host)


if __name__=='__main__':main()
