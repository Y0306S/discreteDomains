"""48 host-local query RGPE workers; original scientific recipe stays pinned."""
import argparse,importlib.util,pickle,sqlite3,sys,traceback,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OP=Path(__file__).resolve().parent
ROOT=OP.parents[1]
sys.path.insert(0,str(ROOT))
from common import *


def policy():
 cfg=load(OP/'allocation.json')
 if cfg['source_recipe_sha256']!=sha(ROOT/'recipe.json'):raise RuntimeError('Scientific recipe changed')
 for name,digest in cfg.get('operational_code_sha256',{}).items():
  if sha(OP/name)!=digest:raise RuntimeError('Operational code changed: '+name)
 return cfg


def record(path,value):atomic(path,dict(value,at=time.time()))


def launch(command,label,host):
 path=OP/host/'logs'/(label+'.log');path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('ab',buffering=0) as log:
  child=subprocess.Popen(command,env=environment(),stdin=subprocess.DEVNULL,stdout=log,
   stderr=subprocess.STDOUT,start_new_session=True)
 r=dict(pid=child.pid,start_ticks=ticks(child.pid),host=host,command=command,log=str(path))
 record(OP/host/'processes'/(label+'.json'),r);return r


def database_check(spec):
 location=importlib.util.spec_from_file_location('database_fleet',OPS/'fleet.py')
 f=importlib.util.module_from_spec(location);location.loader.exec_module(f)
 checked=f.database_check(spec)
 import psycopg2
 with psycopg2.connect(host='127.0.0.1',port=spec['db_port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=5) as conn:
  with conn.cursor() as cursor:
   cursor.execute('SHOW dynamic_shared_memory_type');memory_type=cursor.fetchone()[0]
   if memory_type!='sysv':raise RuntimeError('Database parallel shared memory is not yet configured for full concurrency')
 checked['dynamic_shared_memory_type']=memory_type
 return checked


def audit(task):
 p=ROOT/'runs'/task/'runtime.sqlite'
 if not p.exists():return
 with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
  for key,raw in db.execute("SELECT key,value FROM kv WHERE key LIKE 'measurement/%'"):
   status=pickle.loads(raw)['status']
   if status not in ['complete','safe_failed']:raise RuntimeError('Ambiguous SQL journal '+key)


def task_main(task):
 cfg=verify_files();policy();cfg=dict(cfg,vae_pool=str(OP/('postgres_gpu_20261201/vae_pool.json' if socket.gethostname()==HOSTNAMES['LLMOptimizer3'] else 'vae_pool.json')))
 sys.path[:0]=[str(ROOT),str(TOOLS)]
 sys.path.insert(0,str(OP))
 import rgpe_task_random_fallback as experiment
 sys.path.insert(0,str(OP))
 from client_recovery import resilient_client
 experiment.ModelClient=resilient_client(experiment.ModelClient,OP/'ipc_recovery.jsonl')
 import runner
 runner.recipe=lambda:cfg
 experiment.verify_files=lambda:cfg
 sys.argv=[str(ROOT/'task.py'),task]
 experiment.main()


def worker(host,slot):
 if socket.gethostname()!=HOSTNAMES[host]:raise RuntimeError('Worker is host-local')
 cfg=verify_files();spec=next(s for s in policy()['workers'] if s['host']==host and s['slot']==slot)
 own=lock(OP/host/('worker%02d.lock'%slot))
 db_lease=lock(BOLT/'services'/('slot%s.lock'%slot))
 state=OP/host/'services'/('worker%02d.json'%slot)
 env=dict(environment(),DB_HOST='127.0.0.1',DB_PORT=str(spec['db_port']),DB_NAME='imdb',
  DB_USER='imdb',DB_PASSWORD='imdb',QUERY_LOLBO_VAE_OFFSET=str(slot%24))
 try:
  while not (ROOT/'PAUSE').exists() and not (OP/'PAUSE').exists():
   picked=None
   for task in cfg['tasks']:
    folder=ROOT/'runs'/task
    if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():continue
    try:handle=lock(folder/'task.lock')
    except BlockingIOError:continue
    if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():handle.close();continue
    picked=(task,handle);break
   if picked is None:break
   task,handle=picked
   try:
    audit(task);database_check(spec)
    logpath=ROOT/'logs'/(task+'.log')
    with logpath.open('ab',buffering=0) as log:
     child=subprocess.Popen(['taskset','-c',str(spec['optimizer_cpu']),PYTHON,'-u',str(OP/'fleet.py'),'task','--task',task],
      env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
     record(state,dict(status='running',slot=slot,host=host,task=task,pid=child.pid,
      start_ticks=ticks(child.pid),database_port=spec['db_port'],optimizer_cpu=spec['optimizer_cpu'],postgres_cpus=spec['postgres_cpus']))
     code=child.wait()
    if not (ROOT/'runs'/task/'complete.json').exists() and not (ROOT/'PAUSE').exists() and not (OP/'PAUSE').exists():
     err=dict(task=task,slot=slot,host=host,exit_code=code,reason='Task stopped; audit journal before retry')
     record(ROOT/'task_pauses'/(task+'.json'),err)
     database_check(spec)
   finally:handle.close()
  record(state,dict(status='paused' if (ROOT/'PAUSE').exists() or (OP/'PAUSE').exists() else 'idle',slot=slot,host=host))
 except BaseException as exc:
  record(state,dict(status='failed_slot',slot=slot,host=host,error=repr(exc)));raise
 finally:db_lease.close();own.close()


def health():
 cfg=recipe()
 manifest=OP/('postgres_gpu_20261201/vae_pool.json' if socket.gethostname()==HOSTNAMES['LLMOptimizer3'] else 'vae_pool.json')
 def one(w):
  with urllib.request.urlopen(w['url']+'/health',timeout=120) as response:h=json.load(response)
  if h.get('checkpoint_sha256')!=cfg['vae_sha256']:raise RuntimeError('Unexpected VAE checkpoint')
  return dict(url=w['url'],pid=h.get('pid'),checkpoint_sha256=h.get('checkpoint_sha256'))
 with ThreadPoolExecutor(24) as ex:return list(ex.map(one,load(manifest)['workers']))


def supervise(host):
 if socket.gethostname()!=HOSTNAMES[host]:raise RuntimeError('Supervisor is host-local')
 own=lock(OP/host/'controller.lock');cfg=policy();verify_files()
 record(OP/host/'controller.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),host=host))
 specs=[s for s in cfg['workers'] if s['host']==host];records={}
 try:
  checked=health();record(OP/host/'vae_health.json',dict(healthy=len(checked),services=checked))
  while not (OP/'STOP').exists():
   provisioning=load(OP/host/'ready.json',{});new_ready={r['spec']['slot'] for r in provisioning.get('databases',[])}
   for s in specs:
    i=s['slot']
    if i in records or (s.get('new_database') and i not in new_ready):continue
    existing=load(OP/host/'processes'/('worker%02d.json'%i))
    if alive(existing):records[i]=existing;continue
    try:database_check(s)
    except Exception as exc:
     if type(exc).__name__!='OperationalError' or not any(t in str(exc).lower() for t in ['timeout expired','connection refused','could not connect']):raise
     record(OP/host/'services'/('worker%02d.json'%i),dict(status='waiting_for_database',slot=i,host=host,error=str(exc)))
     continue
    records[i]=launch([PYTHON,'-u',str(OP/'fleet.py'),'worker','--host',host,'--slot',str(i)],'worker%02d'%i,host)
   states=[load(OP/host/'services'/('worker%02d.json'%s['slot']),{}) for s in specs]
   live=sum(alive(r) for r in records.values())
   complete=sum((ROOT/'runs'/t/'complete.json').exists() for t in recipe()['tasks'])
   record(OP/host/'status.json',dict(host=host,status='running' if live else 'starting_or_finished',
    live_workers=live,launched_workers=len(records),capacity=len(specs),logical_cpu_slots=len({c for s in specs for c in s['postgres_cpus']+[s['optimizer_cpu']]}),cpu_quota=28 if host=='LLMOptimizer3' else 64,
    vae_services=24,completed_tasks=complete,workers=states,
    failed_slots=[s for s in states if s.get('status')=='failed_slot']))
   if host=='LLMOptimizer4':
    hosts=[load(OP/h/'status.json',{}) for h in cfg['hosts']]
    fresh=[h for h in hosts if time.time()-h.get('at',0)<90]
    observations=sum(load(ROOT/'runs'/t/'progress.json',{}).get('attempts',0) for t in recipe()['tasks'])
    record(ROOT/'status.json',dict(stage='complete' if complete==200 else 'distributed_running',
     completed_tasks=complete,total_tasks=200,new_evaluations=observations,total_new_evaluations=150200,
     live_workers=sum(h.get('live_workers',0) for h in fresh),worker_capacity=len(cfg['workers']),vae_services=24,
     logical_cpu_slots=sum(len(s['postgres_cpus'])+1 for s in cfg['workers']),cpu_time_quota=156 if 'LLMOptimizer3' in cfg['hosts'] else 128,hosts=hosts,operations=str(OP)))
   if complete==200:break
   time.sleep(15)
 except BaseException as exc:
  record(OP/host/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
 finally:own.close()


def main():
 p=argparse.ArgumentParser();p.add_argument('role',choices=['supervise','worker','task']);p.add_argument('--host');p.add_argument('--slot',type=int);p.add_argument('--task');a=p.parse_args()
 if a.role=='task':task_main(a.task)
 elif a.role=='worker':worker(a.host,a.slot)
 else:supervise(a.host)

if __name__=='__main__':main()
