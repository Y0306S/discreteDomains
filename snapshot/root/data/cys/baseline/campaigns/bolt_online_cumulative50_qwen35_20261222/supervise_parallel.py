#!/usr/bin/env python3
"""Independent bounded restarts: a failed replica never terminates its peers."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from online_common import ROOT,atomic,sha,generation_dir,cohort
OPS=ROOT/'parallel_generation_20261223'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',required=True)
    args=ap.parse_args();workers=[int(x) for x in args.workers.split(',')]
    manifest=json.loads((OPS/'manifest.json').read_text())
    assert sha(ROOT/'generate_parallel.py')==manifest['code_sha256']
    locks=[]; states={};running={};handles={}
    for w in workers:
        assert 0<=w<32
        f=(OPS/f'supervisor_worker_{w}.lock').open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
        states[w]=dict(restarts=0,batch_size=2,status='pending')
    def start(w):
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(w//4),OMP_NUM_THREADS='2',
            MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',
            HF_HUB_DISABLE_PROGRESS_BARS='1',TRANSFORMERS_VERBOSITY='error')
        log=OPS/'logs'/f'worker_{w}.log';log.parent.mkdir(exist_ok=True)
        handles[w]=log.open('ab',buffering=0)
        p=subprocess.Popen([sys.executable,'-u',str(ROOT/'generate_parallel.py'),'--worker',str(w),
            '--batch-size',str(states[w]['batch_size'])],env=env,cwd=ROOT,
            stdout=handles[w],stderr=subprocess.STDOUT,start_new_session=True)
        running[w]=p;states[w].update(status='running',pid=p.pid,gpu=w//4,started_at=time.time())
        atomic(OPS/'launches'/f'worker_{w}.json',states[w])
    for w in workers:
        start(w)
        time.sleep(1)
    while running:
        for w,p in list(running.items()):
            rc=p.poll()
            if rc is None: continue
            handles[w].close();del running[w]
            states[w].update(exit_code=rc,status='finished' if rc==0 else 'failed',at=time.time())
            if rc!=0 and states[w]['restarts']<3 and not (OPS/'STOP').exists():
                states[w]['restarts']+=1
                log=(OPS/'logs'/f'worker_{w}.log').read_text()[-12000:]
                if 'out of memory' in log.lower():states[w]['batch_size']=1
                start(w)
            atomic(OPS/'launches'/f'worker_{w}.json',states[w])
        counts={d:sum((generation_dir(d)/(t+'.json')).exists() for t in cohort(d)) for d in ['query','peptide']}
        atomic(OPS/f'supervisor_{min(workers)}.json',dict(pid=os.getpid(),workers=states,complete_pools=counts,
            stage='warm_start_generation_only',evaluation_started=False,at=time.time()))
        if 0 in workers:
            all_states=[json.loads(p.read_text()) for p in (OPS/'workers').glob('*.json')]
            domains={}
            for domain in ['query','peptide']:
                status=dict(status='complete' if counts[domain]==50 else 'parallel_generating',
                    complete_tasks=counts[domain],tasks=50,evaluated=False,at=time.time(),
                    worker_states=[s for s in all_states if s.get('domain')==domain])
                atomic(generation_dir(domain)/'status.json',status)
                domains[domain]=status
            atomic(ROOT/'cohort2/status.json',dict(status='parallel_warm_start_generation',
                cohort=2,domains=domains,configured_replicas=32,replicas_per_gpu=4,
                evaluation_started=False,updated_at=time.time(),
                evaluation_gate='all50 validated pools plus scoring required before optimization'))
        time.sleep(10)

if __name__=='__main__':main()
