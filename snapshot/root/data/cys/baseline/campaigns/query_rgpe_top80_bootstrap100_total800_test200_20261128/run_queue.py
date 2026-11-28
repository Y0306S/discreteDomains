"""Independent host-local queue agents; no RGPE workload before BOLT completes."""
import argparse
import sys
import traceback
import urllib.request
from common import *

def note(host,status,**values):
    atomic(status_path(host),dict(host=host,status=status,at=time.time(),**values))

def wait_for(host,predicate,reason):
    while not predicate():
        if (ROOT/'CANCEL').exists():raise RuntimeError('RGPE queue canceled')
        note(host,'queued',reason=reason,bolt_completed=load(BOLT/'status.json',{}).get('completed_tasks'))
        time.sleep(30)

def terminate_owned(record):
    if not alive(record):return
    os.kill(record['pid'],signal.SIGTERM)
    deadline=time.time()+30
    while alive(record) and time.time()<deadline:time.sleep(.25)
    if alive(record):raise RuntimeError('Owned process did not stop; refusing takeover')

def health(port):
    with urllib.request.urlopen('http://127.0.0.1:%s/health'%port,timeout=10) as response:return json.load(response)

def supervise_vae(cfg):
    host='LLMOptimizer3';verify_bolt_completion(cfg)
    # Existing independently supervised forwards keep their ports and token.
    (MIG/'STOP_vae').touch(exist_ok=True)
    deadline=time.time()+45;supervisor=load(MIG/'processes/vae_supervisor.json')
    while alive(supervisor) and time.time()<deadline:time.sleep(1)
    if alive(supervisor):raise RuntimeError('Old VAE supervisor has not yielded')
    specs=load(MIG/'vae_services.json')['services']
    for spec in specs:
        terminate_owned(load(MIG/'processes'/('vae%02d.json'%spec['slot'])))
    atomic(ROOT/'queue/vae_handoff.json',dict(old_supervisor_stopped=True,after_all_bolt_tasks=True,at=time.time()))
    while not (ROOT/'CANCEL').exists():
        ready=[];errors=[]
        for spec in specs:
            label='vae%02d'%spec['slot'];record=load(ROOT/'processes'/(label+'.json'))
            if not alive(record):
                old=spec['command'];token=old[old.index('--token-file')+1];cpu=old[old.index('--cpu')+1]
                cmd=[PYTHON,'-u',str(TOOLS/'query_vae_service.py'),'--gpu',str(spec['gpu']),
                    '--cpu',cpu,'--port',str(spec['port']),'--token-file',token,
                    '--native',cfg['native'],'--memory-fraction','.02']
                record=spawn(cmd,label)
            try:
                result=health(spec['port'])
                if result.get('checkpoint_sha256')!=cfg['vae_sha256']:raise ValueError('Wrong VAE checkpoint on reused port')
                if not alive(record) or result.get('pid')!=record['pid']:raise ValueError('VAE port is not owned by this queue')
                ready.append(spec['slot'])
            except Exception as exc:errors.append(dict(slot=spec['slot'],error=str(exc)))
        atomic(ROOT/'queue/vae_ready.json',dict(ready=len(ready)==16,live=len(ready),errors=errors,
            checkpoint_sha256=cfg['vae_sha256'],recipe_sha256=sha(ROOT/'recipe.json'),at=time.time()))
        note(host,'running_vae' if len(ready)==16 else 'starting_vae',live=len(ready),errors=errors)
        time.sleep(15)

def worker(spec):
    sys.path.insert(0,str(OPS));import fleet
    host=spec['host'];cfg=verify_files();verify_bolt_completion(cfg)
    own=lock(ROOT/'services'/('slot%s.lock'%spec['slot']))
    database_lease=lock(BOLT/'services'/('slot%s.lock'%spec['slot']))
    path=ROOT/'services'/('worker%02d.status.json'%spec['slot'])
    env=fleet.environment('bolt',spec)
    try:
        while not (ROOT/'PAUSE').exists():
            picked=None
            for task in cfg['tasks']:
                folder=ROOT/'runs'/task
                if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():continue
                try:lease=lock(folder/'task.lock')
                except BlockingIOError:continue
                if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():lease.close();continue
                picked=(task,lease);break
            if picked is None:
                atomic(path,dict(status='idle',slot=spec['slot'],host=host,at=time.time()))
                if all((ROOT/'runs'/t/'complete.json').exists() or (ROOT/'task_pauses'/(t+'.json')).exists() for t in cfg['tasks']):return
                time.sleep(5);continue
            task,lease=picked
            try:
                fleet.database_check(spec)
                logpath=ROOT/'logs'/(task+'.log')
                with logpath.open('ab',buffering=0) as log:
                    child=subprocess.Popen(['taskset','-c',str(spec['optimizer_cpu']),PYTHON,'-u',str(ROOT/'task.py'),task],
                        env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    atomic(path,dict(status='running',slot=spec['slot'],host=host,task=task,child_pid=child.pid,at=time.time()))
                    code=child.wait()
                if not (ROOT/'runs'/task/'complete.json').exists() and not (ROOT/'PAUSE').exists():
                    error=dict(task=task,exit_code=code,slot=spec['slot'],host=host,log=str(logpath),
                        reason='Task stopped before target; audit journal before retry',at=time.time())
                    atomic(ROOT/'task_pauses'/(task+'.json'),error)
                    atomic(ROOT/'runs'/task/'error.json',error)
                    fleet.database_check(spec)
            finally:lease.close()
        atomic(path,dict(status='paused',slot=spec['slot'],host=host,at=time.time()))
    except BaseException as exc:
        atomic(path,dict(status='failed_slot',slot=spec['slot'],host=host,error=repr(exc),at=time.time()));raise
    finally:database_lease.close();own.close()

def prepare(cfg,host):
    if host!='LLMOptimizer4':return
    preparation=ROOT/'prefilter/complete.json'
    if preparation.exists():
        if load(preparation)['recipe_sha256']!=sha(ROOT/'recipe.json'):raise ValueError('Preparation recipe changed')
        return
    note(host,'preparing_shared_initialization_and_source_screen')
    for script,python in [('prepare_features.py',PYTHON),('prepare_sources.py',cfg['model_python'])]:
        with (ROOT/'logs'/(script+'.log')).open('ab',buffering=0) as stream:
            subprocess.run(['taskset','-c','60',python,'-u',str(ROOT/script)],env=environment(),
                stdout=stream,stderr=subprocess.STDOUT,check=True)

def supervise_cpu(cfg,host):
    sys.path.insert(0,str(OPS));import fleet
    wait_for(host,lambda:load(ROOT/'queue/vae_ready.json',{}).get('ready') and
        time.time()-load(ROOT/'queue/vae_ready.json',{}).get('at',0)<60,'waiting for matching author VAE services')
    prepare(cfg,host)
    wait_for(host,lambda:(ROOT/'prefilter/complete.json').exists(),'waiting for shared source screening')
    placement=load(MIG/('placement.json' if host=='LLMOptimizer4' else 'placement_cpu5.json'))
    specs=placement['workers'];deadline=time.time()+120
    for spec in specs:
        label='sql%02d'%spec['slot'];old=load(MIG/'processes'/(label+'.json'))
        while alive(old):
            state=load(BOLT/'services'/('worker%02d.status.json'%spec['slot']),{})
            if state.get('status') in ('idle','paused'):
                fleet.database_check(spec);terminate_owned(old);break
            if time.time()>deadline:raise RuntimeError('BOLT worker has not yielded its database')
            time.sleep(1)
        fleet.database_check(spec)
    atomic(ROOT/'queue'/(host+'.handoff.json'),dict(host=host,slots=[s['slot'] for s in specs],
        databases_verified_idle=True,after_all_bolt_tasks=True,at=time.time()))
    while not (ROOT/'CANCEL').exists():
        live=0;failures=[]
        for spec in specs:
            label='sql%02d'%spec['slot'];record=load(ROOT/'processes'/(label+'.json'))
            if record is None and not (ROOT/'PAUSE').exists():
                record=spawn([PYTHON,'-u',str(ROOT/'run_queue.py'),'worker','--host',host,'--slot',str(spec['slot'])],label)
            state=load(ROOT/'services'/('worker%02d.status.json'%spec['slot']),{})
            if alive(record):live+=1
            elif record and state.get('status') not in ('idle','paused'):
                failures.append(dict(slot=spec['slot'],state=state,reason='No automatic replay of crashed SQL workers'))
        complete=sum((ROOT/'runs'/t/'complete.json').exists() for t in cfg['tasks'])
        note(host,'complete' if complete==200 else 'running',live_workers=live,completed_tasks=complete,failures=failures)
        if complete==200:return
        time.sleep(15)

def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['supervise','worker']);p.add_argument('--host',required=True,choices=list(HOSTNAMES))
    p.add_argument('--slot',type=int);args=p.parse_args();host=args.host
    if socket.gethostname()!=HOSTNAMES[host]:raise ValueError('Queue role is host-local')
    if args.role=='worker':
        placement=load(MIG/('placement.json' if host=='LLMOptimizer4' else 'placement_cpu5.json'))
        worker(next(s for s in placement['workers'] if s['slot']==args.slot));return
    own=lock(ROOT/'queue'/(host+'.lock'))
    atomic(ROOT/'processes'/('queue_'+host+'.json'),dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),host=host,at=time.time()))
    try:
        wait_for(host,lambda:(ROOT/'queue/ARMED.json').exists(),'waiting for validated queue entry')
        cfg=verify_files()
        if load(ROOT/'queue/ARMED.json')['recipe_sha256']!=sha(ROOT/'recipe.json'):raise ValueError('Queue arm identity changed')
        wait_for(host,lambda:bolt_ready(cfg),'waiting for all 200 BOLT tasks, including deferred tasks')
        verify_bolt_completion(cfg)
        if host=='LLMOptimizer3':supervise_vae(cfg)
        else:supervise_cpu(cfg,host)
    except BaseException as exc:
        note(host,'failed',error=repr(exc),traceback=traceback.format_exc());raise
    finally:own.close()

if __name__=='__main__':main()
