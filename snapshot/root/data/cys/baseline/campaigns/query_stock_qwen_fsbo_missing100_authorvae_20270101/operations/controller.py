"""Recover this run's services and manage CPU-host worker pools independently."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'operations')]
from query_protocol import atomic
from qwen_inference_transport import http_json
from run import lock,read,verify
import start_services


def broker():
    recipe=read('recipe.json')
    config=dict(name='query-stock-qwen-broker',cpus=start_services.DEPLOYMENT['broker_cpus'],port=22110,
                identities=[recipe['models']['orpo']['identity']],task_affinity=False,
                replicas=[f'http://127.0.0.1:{22100+i}' for i in range(4)],
                journal=str(ROOT/'services/inference.sqlite'))
    path=ROOT/'services/broker.json'
    atomic(path,config)
    return start_services.start('broker',[start_services.QUERY_PY,
        str(ROOT/'code/qwen_inference_server.py'),'broker','--config',str(path)],
        dict(os.environ,PYTHONPATH=str(ROOT/'query_deps'),CUDA_VISIBLE_DEVICES='',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))


def ensure_host(host):
    try:
        command=['ssh','-N','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes',
                 '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3']
        for port in [22110,22120,22121]:
            command += ['-R',f'127.0.0.1:{port}:127.0.0.1:{port}']
        command += [host]
        start_services.start('tunnel-'+host,command,dict(os.environ))
        # Verify both forwarding and the expected stock model identity on that host.
        probe="import json,urllib.request;h=json.load(urllib.request.urlopen('http://127.0.0.1:22110/health',timeout=10));assert h['ready'];assert all(v['adapter'] is None for v in h['identities']);print('ready')"
        subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,
                        shlex.join([start_services.QUERY_PY,'-c',probe])],
                       stdout=subprocess.DEVNULL,timeout=25,check=True)
        command=shlex.join([start_services.QUERY_PY,str(ROOT/'operations/launch_host.py'),
                            '--host',host])
        receipt=subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',
                                         host,command],timeout=20,text=True)
        return host,dict(status='running',manager=json.loads(receipt),at=time.time())
    except Exception as exc:
        return host,dict(status='retrying_host',error=repr(exc),at=time.time())


def progress(hosts):
    cfg=read('recipe.json');done=[];held=[];rows=0;started=[]
    for task in cfg['tasks']:
        directory=ROOT/'tasks'/task
        if (directory/'complete.json').exists():done.append(task);rows+=800
        else:
            if (directory/'error.json').exists():held.append(task)
            path=directory/'progress.json'
            if path.exists():
                p=json.loads(path.read_text());rows+=p['rows'];started.append(task)
    workers=[]
    for path in (ROOT/'services').glob('LLMOptimizer*.host.json'):
        workers.append(json.loads(path.read_text()))
    out=dict(status='complete' if len(done)==100 else 'running',at=time.time(),
        archived_completed_tasks=100,new_completed_tasks=len(done),total_completed_tasks=100+len(done),
        fresh_measurements=rows,fresh_budget=80000,started_incomplete=len(started),
        held_tasks=held,completed_tasks=done,hosts=hosts,worker_managers=workers,
        priority_completed=sum(t in done for t in cfg['missing_priority_tasks']),priority_total=20,
        first50_training_source_ready=all(t in done for t in cfg['missing_priority_tasks']))
    atomic(ROOT/'status.json',out)
    return out


def main():
    with lock(ROOT/'services/controller.lock'):
        verify()
        for name in ['evidence/tests.json','evidence/model_canary.json',
                     'evidence/LLMOptimizer4.oracle_canary.json','evidence/LLMOptimizer5.oracle_canary.json']:
            assert read(name)['passed'], name
        host_names=list(read('allocation.json')['hosts'])
        hosts={}
        last_ensure=0
        while not (ROOT/'PAUSE').exists():
            if time.monotonic()-last_ensure>60:
                start_services.main()
                try:
                    broker()
                    http_json('http://127.0.0.1:22110/health',timeout=10)
                    with ThreadPoolExecutor(max_workers=len(host_names)) as pool:
                        hosts=dict(pool.map(ensure_host,host_names))
                except Exception as exc:
                    hosts=dict(controller=dict(status='waiting_for_services',error=repr(exc)))
                last_ensure=time.monotonic()
            state=progress(hosts)
            if state['status']=='complete':return
            time.sleep(15)
        state=progress(hosts);state['status']='paused_draining';atomic(ROOT/'status.json',state)


if __name__=='__main__':main()
