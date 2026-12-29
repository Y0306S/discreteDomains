"""Start campaign services, forwards, host queues and training with process receipts."""
import argparse
import json
import os
from pathlib import Path
import secrets
import socket
from common import ROOT,PY,MODEL_PY,read,atomic,spawn,verify_pins

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['gpu','forwards','host','training','scheduler']);p.add_argument('--host');p.add_argument('--domain');p.add_argument('--after-group',type=int);a=p.parse_args()
    cfg=verify_pins()
    if a.action=='gpu':
        assert socket.gethostname()==cfg['hosts']['LLMOptimizer3']['hostname']
        for i in range(4):
            print(json.dumps(spawn('peptide_service%d'%i,[PY,'-u',str(ROOT/'code/peptide_service.py'),'--gpu',str(i),'--cpu',str(i),'--port',str(22860+i)])))
    elif a.action=='forwards':
        assert socket.gethostname()==cfg['hosts']['Controller']['hostname']
        base=['ssh','-NT','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
        command=base[:]
        # Dedicated query forwarding ports, leaving the predecessor's frozen
        # peptide services/forwards available for the later peptide stage.
        for i in range(24):command+=['-L','127.0.0.1:%d:127.0.0.1:%d'%(25900+i,23300+i)]
        print(json.dumps(spawn('gpu_forward',command+['LLMOptimizer3'])))
        for host in ['LLMOptimizer4','LLMOptimizer5']:
            command=base[:]
            for i in range(24):command+=['-R','127.0.0.1:%d:127.0.0.1:%d'%(26900+i,25900+i)]
            print(json.dumps(spawn(host+'_forward',command+[host])))
    elif a.action=='host':
        assert socket.gethostname()==cfg['hosts'][a.host]['hostname']
        print(json.dumps(spawn(a.host+'_queue',[PY,'-u',str(ROOT/'code/host.py'),'--host',a.host])))
    elif a.action=='training':
        assert socket.gethostname()==cfg['hosts']['LLMOptimizer4']['hostname']
        # Training is one shared model. Eight BLAS threads avoid oversubscribing
        # the tiny 50-observation episodic matrices; evaluation uses all hosts.
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
        print(json.dumps(spawn('%s_training%d'%(a.domain,a.after_group),[MODEL_PY,'-u',str(ROOT/'code/train.py'),'--domain',a.domain,'--after-group',str(a.after_group),'--cpus','0,8,16,24,32,40,48,56'],env)))
    else:
        assert socket.gethostname()==cfg['hosts']['Controller']['hostname']
        print(json.dumps(spawn('scheduler',[PY,'-u',str(ROOT/'code/scheduler.py')])))

if __name__=='__main__':main()
