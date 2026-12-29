"""Launch owned services and independent host queues; verify process identities."""
import argparse
import json
import os
from pathlib import Path
import socket
import time
from runtime import ROOT,PY,atomic,environment,load,plan,remote,spawn,verify_pins

def gpu():
    assert socket.gethostname()=='cs-0b2cd-18deb-server'
    verify_pins()
    cfg=plan();cpus=sorted(os.sched_getaffinity(0))
    for i,port in enumerate(cfg['math_ports']):
        spawn('math_'+str(port),[PY,'-u',str(ROOT/'code/math_service.py'),
            '--port',str(port),'--cpu',str(cpus[i]),'--token-file',str(ROOT/'services/token')],
            dict(environment(),CUDA_VISIBLE_DEVICES=str(i)))
    recipe=load(ROOT/'rgpe/recipe.json')
    for i,port in enumerate(cfg['vae_ports']):
        spawn('vae_'+str(port),[PY,'-u',str(ROOT/'code/vae_server.py'),
            '--gpu',str(4+i),'--cpu',str(cpus[4+i]),'--port',str(port),
            '--vae',recipe['vae'],'--gpu-memory-fraction','.20','--max-weight-banks','128',
            '--skip-identical-weights','--http-keepalive'])

def tunnels(host):
    ports=plan()['math_ports']+plan()['vae_ports']
    # Each tunnel is owned by the controller, exposing GPU localhost services
    # directly to the controller or through reverse forwards on CPU hosts.
    cmd=['ssh','-N','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20']
    flag='-L' if host=='Controller' else '-R'
    for port in ports:cmd += [flag,'127.0.0.1:%d:127.0.0.1:%d'%(port,port)]
    if host=='Controller':
        cmd+=['LLMOptimizer3']
    else:
        # -R must originate on GPU so its forwarding destination is GPU-local.
        # Use an explicit jump chain via a controller local forward: remote
        # reverse forwards connect to the controller's verified GPU tunnels.
        cmd += [host]
    spawn('tunnel_'+host,cmd)

def queue(host):
    cfg=plan()['hosts'][host]
    assert socket.gethostname()==cfg['hostname']
    spawn('dispatcher_'+host,[PY,'-u',str(ROOT/'code/dispatch.py'),'--host',host])

def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['gpu','tunnel','queue'])
    p.add_argument('--host',default='Controller');a=p.parse_args()
    if a.role=='gpu':gpu()
    elif a.role=='tunnel':tunnels(a.host)
    else:queue(a.host)

if __name__=='__main__':main()
