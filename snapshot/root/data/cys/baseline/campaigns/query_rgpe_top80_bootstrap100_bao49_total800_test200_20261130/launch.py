"""Local RGPE optimizers, remote exclusively leased SQL, and remote frozen VAEs."""
import argparse
import select
import traceback
import urllib.request
from common import *


def database_check(spec):
    import psycopg2
    with psycopg2.connect(host='127.0.0.1',port=spec['local_db_port'],dbname='imdb',
            user='imdb',password='imdb',connect_timeout=10) as conn:
        with conn.cursor() as cursor:
            cursor.execute('SHOW data_directory');actual=cursor.fetchone()[0]
            if actual!=spec['pgdata']:raise RuntimeError('Forwarded database mismatch: '+actual)
            cursor.execute("SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND pid<>pg_backend_pid() AND state='active'")
            active=cursor.fetchone()[0]
            if active:raise RuntimeError('Database still has active sessions: '+str(active))
    return dict(pgdata=actual,active=active)


def remote_lease(spec):
    child=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',spec['host'],
        PYTHON,'-u',str(ROOT/'remote_lease.py'),str(spec['slot'])],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=None,text=True)
    if not select.select([child.stdout],[],[],45)[0] or child.stdout.readline().strip()!='READY':
        child.stdin.close();child.wait(timeout=15);raise RuntimeError('Could not lease SQL slot '+str(spec['slot']))
    return child


def task_env(spec):
    return dict(environment(),DB_HOST='127.0.0.1',DB_PORT=str(spec['local_db_port']),
        DB_NAME='imdb',DB_USER='imdb',DB_PASSWORD='imdb',QUERY_LOLBO_VAE_OFFSET=str(spec['slot']))


def worker(slot,canary=None):
    cfg=verify_files();spec=next(s for s in load(ROOT/'placement.json') if s['slot']==slot)
    own=lock(ROOT/'services'/('local_slot%s.lock'%slot));lease=remote_lease(spec)
    status=ROOT/'services'/('worker%02d.status.json'%slot)
    try:
        while not (ROOT/'PAUSE').exists():
            picked=None
            for task in ([canary] if canary else cfg['tasks']):
                folder=ROOT/'runs'/task
                if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():continue
                try:handle=lock(folder/'task.lock')
                except BlockingIOError:continue
                if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():handle.close();continue
                picked=(task,handle);break
            if picked is None:break
            task,handle=picked
            try:
                if lease.poll() is not None:raise RuntimeError('Remote SQL lease lost')
                check=database_check(spec)
                command=['taskset','-c',str(spec['local_optimizer_cpu']),PYTHON,'-u',str(ROOT/'task.py'),task]
                if canary:command+=['--max-rounds','1']
                with (ROOT/'logs'/(task+'.log')).open('ab',buffering=0) as log:
                    child=subprocess.Popen(command,env=task_env(spec),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    atomic(status,dict(status='canary' if canary else 'running',slot=slot,task=task,
                        pid=child.pid,start_ticks=ticks(child.pid),host=socket.gethostname(),database=check,at=time.time()))
                    while child.poll() is None:
                        if lease.poll() is not None:
                            child.terminate();child.wait(timeout=30);raise RuntimeError('SQL lease connection lost; task needs journal audit')
                        time.sleep(2)
                    code=child.returncode
                success=(code==0 and (canary or (ROOT/'runs'/task/'complete.json').exists()))
                if not success and not (ROOT/'PAUSE').exists():
                    error=dict(task=task,exit_code=code,slot=slot,reason='Task ended before target; audit journal before retry',at=time.time())
                    atomic(ROOT/'task_pauses'/(task+'.json'),error)
                    database_check(spec)
                    if canary:raise RuntimeError('Canary failed: '+task)
                if canary:
                    progress=load(ROOT/'runs'/task/'progress.json',{})
                    if progress.get('completed_rounds')!=1 or progress.get('rows')!=59:raise RuntimeError('Canary did not measure ten proposals')
                    atomic(ROOT/'evidence/canary.json',dict(task=task,progress=progress,passed=True,at=time.time()))
                    break
            finally:handle.close()
        atomic(status,dict(status='paused' if (ROOT/'PAUSE').exists() else 'idle',slot=slot,at=time.time()))
    except BaseException as exc:
        atomic(status,dict(status='failed_slot',slot=slot,error=repr(exc),at=time.time()));raise
    finally:
        try:
            if lease.poll() is None:lease.stdin.write('close\n');lease.stdin.flush()
            lease.stdin.close();lease.wait(timeout=20)
        finally:own.close()


def health():
    cfg=recipe();ready=[]
    for item in load(cfg['vae_pool'])['workers']:
        with urllib.request.urlopen(item['url']+'/health',timeout=15) as response:info=json.load(response)
        if info.get('checkpoint_sha256')!=cfg['vae_sha256']:raise ValueError('Wrong frozen VAE')
        ready.append(item['url'])
    return ready


def update(stage,**values):
    cfg=recipe();states=[load(p,{}) for p in (ROOT/'services').glob('worker*.status.json')]
    completed=sum((ROOT/'runs'/t/'complete.json').exists() for t in cfg['tasks'])
    rows=sum(load(ROOT/'runs'/t/'progress.json',{}).get('attempts',0) for t in cfg['tasks'])
    atomic(ROOT/'status.json',dict(stage=stage,total_tasks=len(cfg['tasks']),completed_tasks=completed,
        new_evaluations=rows,total_new_evaluations=751*len(cfg['tasks']),workers=states,at=time.time(),**values))


def supervise():
    if socket.gethostname()!=recipe()['local_optimizer_host']:raise ValueError('Launch on the local CPU optimizer host')
    own=lock(ROOT/'services/controller.lock');forward=None
    try:
        cfg=recipe();record=load(ROOT/'processes/forward.json')
        if not alive(record):
            record=spawn(record['command'],'forward')
        time.sleep(2)
        if not alive(record):raise RuntimeError('SSH forwards failed to start')
        ready=health();update('preparing_original_Bao',vae_services=len(ready))
        for script,python,marker in [('prepare_bao.py',PYTHON,'initialization/complete.json'),
                ('screen_initialization.py',MODEL_PYTHON,'prefilter/complete.json')]:
            if not (ROOT/marker).exists():
                with (ROOT/'logs'/(script+'.log')).open('ab',buffering=0) as log:
                    subprocess.run([python,'-u',str(ROOT/script)],env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
        verify_files()
        if not (ROOT/'evidence/canary.json').exists():
            update('live_canary',task='CEB_11A11')
            record=spawn([PYTHON,'-u',str(ROOT/'launch.py'),'worker','--slot','0','--canary','CEB_11A11'],'canary')
            while alive(record):update('live_canary',task='CEB_11A11');time.sleep(10)
            if not load(ROOT/'evidence/canary.json',{}).get('passed'):raise RuntimeError('Canary did not pass; see task log')
        records=[spawn([PYTHON,'-u',str(ROOT/'launch.py'),'worker','--slot',str(s['slot'])],
            'worker%02d'%s['slot']) for s in load(ROOT/'placement.json')]
        while True:
            live=sum(alive(r) for r in records)
            update('running' if live else 'workers_finished',live_workers=live)
            if not live:break
            time.sleep(15)
        complete=load(ROOT/'status.json')['completed_tasks']
        update('complete' if complete==len(cfg['tasks']) else 'needs_attention',live_workers=0)
    except BaseException as exc:
        update('failed',error=repr(exc),traceback=traceback.format_exc());raise
    finally:own.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['supervise','worker']);p.add_argument('--slot',type=int);p.add_argument('--canary');args=p.parse_args()
    if args.role=='supervise':supervise()
    else:worker(args.slot,args.canary)


if __name__=='__main__':main()
