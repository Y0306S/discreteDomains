#!/usr/bin/env python3
"""Finite CPU queues. SQL receipts are journaled; failures isolate one task."""
import argparse,concurrent.futures,fcntl,hashlib,json,os,shlex,shutil,signal,socket,subprocess,sys,time,traceback,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
PY='/root/data/cys/envs/bolt_clean_venv/bin/python'
PG=Path('/root/data/cys/envs/pg16/bin')
SOURCE=Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/databases/LLMOptimizer4/w22')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with tmp.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def ticks(pid):
 try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
 except OSError:return None
def lock(p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a')
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BaseException:f.close();raise
 return f
def spec(host,slot):return read(R/'allocation.json')['hosts'][host]['slots'][slot]
def env(s=None):
 e=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',LD_LIBRARY_PATH='/root/data/cys/envs/pg16/lib')
 if s:e.update(DB_HOST='127.0.0.1',DB_PORT=str(s['db_port']),DB_NAME='imdb',DB_USER='imdb',DB_PASSWORD='imdb',QUERY_LOLBO_VAE_OFFSET=str(s['index']))
 return e
def verify():
 c=read(R/'recipe.json');assert len(c['tasks'])==len(set(c['tasks']))==50
 assert (c['rounds'],c['batch_size'],c['total_observations'],c['new_evaluations'],c['fresh_evaluations_per_task'])==(75,10,800,750,770)
 for p,h in dict(c['pinned_files'],**read(R/'operational_pins.json')).items():
  if sha(p)!=h:raise ValueError('Pinned dependency changed: '+p)
 return c
def pgcheck(s):
 import psycopg
 with psycopg.connect(host='127.0.0.1',port=s['db_port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=15) as conn:
  with conn.cursor() as q:
   q.execute("select pid,state,application_name from pg_stat_activity where backend_type='client backend' and pid<>pg_backend_pid()")
   clients=q.fetchall();assert not clients,('Database already in use',s['db_port'],clients)
   q.execute("LOAD 'pg_hint_plan'");settings={}
   for name in ['data_directory','temp_tablespaces','temp_file_limit','work_mem','shared_buffers','max_parallel_workers_per_gather','pg_hint_plan.enable_hint']:
    q.execute('SHOW '+name);settings[name]=q.fetchone()[0]
   assert settings['data_directory']==s['pgdata'] and settings['pg_hint_plan.enable_hint']=='on'
   assert settings['temp_tablespaces']==s.get('temp_tablespace_name','query_hybrid_temp')
   for table,n in [('title',2528312),('movie_info',14835720)]:
    q.execute('SELECT count(*) FROM '+table);assert q.fetchone()[0]==n
 pid=int((Path(s['pgdata'])/'postmaster.pid').read_text().splitlines()[0])
 subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-pc',','.join(map(str,s['postgres_cpus'])),str(pid)],check=True,stdout=subprocess.DEVNULL)
 # Existing auxiliary children inherit the original larger CPU group; bind these too.
 for d in Path('/proc').iterdir():
  if not d.name.isdigit():continue
  try:
   fields=(d/'stat').read_text().rsplit(')',1)[1].split()
   if int(fields[1])==pid:subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-pc',','.join(map(str,s['postgres_cpus'])),d.name],check=True,stdout=subprocess.DEVNULL)
  except (OSError,ValueError,ProcessLookupError):pass
  except subprocess.CalledProcessError:
   # A just-closed verification connection may exit between stat and taskset.
   try:current=(d/'stat').read_text().rsplit(')',1)[1].split()
   except FileNotFoundError:continue
   if current[0]!='Z' and int(current[1])==pid:raise
 return dict(spec=s,pid=pid,start_ticks=ticks(pid),settings=settings,at=time.time(),hostname=socket.gethostname())
def provision(a):
 slots=read(R/'allocation.json')['hosts'][a.host]['slots'];records=[]
 with lock(R/'locks'/f'{a.host}.provision.lock'):
  for s in slots:
   out=R/'infrastructure'/f'{a.host}.w{s["slot"]:02}.json'
   if s['existing']:
    with lock(Path(s['pgdata'])/'.bolt_cpu_use.lock'):record=pgcheck(s)
    atomic(out,record);print(json.dumps(dict(slot=s['slot'],existing=True,ready=True)),flush=True);continue
   data=Path(s['pgdata']);scratch=Path(s['temp_tablespace_dir']);sock=data.parent/f'socket{s["slot"]:02}'
   if (data/'postmaster.pid').exists():
    if not out.exists():raise RuntimeError('Unowned postmaster at '+str(data))
    try:lease=lock(data/'.bolt_cpu_use.lock')
    except BlockingIOError:
     old=read(out);assert old['spec']==s and ticks(old['pid'])==old['start_ticks'];continue
    with lease:record=pgcheck(s)
    atomic(out,record);continue
   assert str(data).startswith('/dev/shm/bolt_online_query_cohort2_20261223/'), 'Unexpected clone target'
   assert not (data/'postmaster.pid').exists(), 'Cannot copy into live database'
   # Partial, never-started provisioner copies may be resumed only by per-file SHA verification.
   # Keep >=12GiB tmpfs and >=24GiB cgroup RAM beyond this clone.
   fs=shutil.disk_usage('/dev/shm');assert fs.free>22*2**30
   assert int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())>34*2**30
   assert not (SOURCE/'postmaster.pid').exists()
   info=subprocess.check_output([str(PG/'pg_controldata'),str(SOURCE)],text=True,env=env())
   assert 'Database cluster state:               shut down' in info
   control=(SOURCE/'global/pg_control').read_bytes();files=[]
   def copytree(src,dst):
    dst.mkdir(parents=True,exist_ok=True);os.chown(dst,10000,10000);dst.chmod(0o700)
    for old in sorted(src.iterdir()):
     new=dst/old.name
     if old.is_symlink():
      assert src==SOURCE/'pg_tblspc';target=scratch/old.name;copytree(old.resolve(),target);assert not new.exists() or new.is_symlink();new.unlink(missing_ok=True);new.symlink_to(target);os.lchown(new,10000,10000)
     elif old.is_dir():copytree(old,new)
     else:
      before=old.stat()
      for attempt in range(12):
       try:
        expected=sha(old)
        if not new.exists() or new.stat().st_size!=before.st_size or sha(new)!=expected:
         temporary=new.with_name(new.name+'.copying')
         with old.open('rb') as reader,temporary.open('wb') as writer:
          for b in iter(lambda:reader.read(8<<20),b''):writer.write(b)
         assert sha(temporary)==expected;os.replace(temporary,new)
        assert sha(new)==expected;break
       except OSError as exc:
        if exc.errno!=5 or attempt==11:raise
        print(json.dumps(dict(source_read_retry=str(old),attempt=attempt+1)),flush=True);time.sleep(min(2**attempt,4))
      after=old.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
      shutil.copystat(old,new);os.chown(new,10000,10000);files.append(dict(path=str(new),size=before.st_size,sha256=expected))
   copytree(SOURCE,data)
   assert control==(SOURCE/'global/pg_control').read_bytes() and not (SOURCE/'postmaster.pid').exists()
   atomic(R/'operations'/f'{a.host}.copy{s["slot"]:02}.json',dict(source=str(SOURCE),files=files,at=time.time()))
   sock.mkdir(parents=True,exist_ok=True);os.chown(sock,10000,10000);sock.chmod(0o700)
   opts=['-p',str(s['db_port']),'-h','127.0.0.1','-k',str(sock)]
   for k,v in dict(dynamic_library_path='/root/data/cys/envs/hpo_benchmark/lib:/root/data/cys/envs/pg16/lib',dynamic_shared_memory_type='sysv',max_connections=12,shared_buffers='1GB',work_mem='64MB',max_parallel_workers_per_gather=2,max_parallel_workers=2,temp_file_limit='2GB',autovacuum='off').items():opts+=['-c',f'{k}={v}']
   cmd=['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-c',','.join(map(str,s['postgres_cpus'])),str(PG/'pg_ctl'),'-D',str(data),'-l',str(data/'bolt.log'),'-o',shlex.join(opts),'-w','-t','90','start']
   subprocess.run(cmd,check=True,cwd='/tmp',env=env(),timeout=120)
   with lock(data/'.bolt_cpu_use.lock'):record=pgcheck(s)
   atomic(out,record);print(json.dumps(dict(slot=s['slot'],existing=False,ready=True)),flush=True)
def tunnel(a):
 import concurrent.futures
 with lock(R/'locks'/f'{a.host}.tunnel.lock'):
  key='/root/.ssh/id_ed25519' if a.host=='Controller' else '/root/.ssh/bolt_focus_vae'
  known='/root/.ssh/known_hosts' if a.host=='Controller' else '/root/.ssh/bolt_focus_known_hosts' if a.host=='LLMOptimizer4' else '/root/.ssh/bolt_cpu5_known_hosts'
  if a.host=='LLMOptimizer5':key='/root/.ssh/bolt_cpu5_vae'
  cmd=['ssh','-o','UserKnownHostsFile='+known,'-N','-T','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=yes','-i',key,'-p','36449']
  for i,p in enumerate(list(range(23300,23324))+list(range(27300,27324))):cmd+=['-L',f'127.0.0.1:{28300+i}:127.0.0.1:{p}']
  cmd+=['root@ssh-cn-huabei1.ebcloud.com']
  with (R/'logs'/f'{a.host}.ssh.log').open('ab') as f:p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  try:
   time.sleep(2)
   if p.poll() is not None:raise RuntimeError('SSH forward failed; inspect SSH log')
   c=read(R/'recipe.json')
   def check(i):
    with urllib.request.urlopen(f'http://127.0.0.1:{28300+i}/health',timeout=60) as response:h=json.load(response)
    assert h['checkpoint_sha256']==c['vae_sha256'];return dict(port=28300+i,health=h)
   with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:health=list(ex.map(check,range(48)))
   atomic(R/'services'/f'{a.host}.tunnel.json',dict(pid=p.pid,start_ticks=ticks(p.pid),supervisor_pid=os.getpid(),hostname=socket.gethostname(),health=health,at=time.time()))
   p.wait()
  finally:
   if p.poll() is None:p.terminate();p.wait(timeout=15)
def run_task(a):
 c=verify();s=spec(a.host,a.slot);assert a.task in c['tasks'];os.environ.update(env(s));os.sched_setaffinity(0,{s['optimizer_cpu']})
 folder=R/'runs'/a.task
 with lock(folder/'task.lock'),lock(Path(s['pgdata'])/'.bolt_cpu_use.lock'):
  if (folder/'complete.json').exists():return
  if (folder/'failed.json').exists():raise RuntimeError('Task requires manual failure review')
  pg=pgcheck(s)
  with urllib.request.urlopen(f'http://127.0.0.1:{28300+s["index"]%48}/health',timeout=60) as response:h=json.load(response)
  assert h['checkpoint_sha256']==c['vae_sha256']
  if (folder/'execution_start.json').exists():
   old=read(folder/'execution_start.json');atomic(folder/'executions'/('start_'+str(old['pid'])+'_'+str(old['start_ticks'])+'.json'),old)
  atomic(folder/'execution_start.json',dict(task=a.task,host=a.host,pid=os.getpid(),start_ticks=ticks(os.getpid()),db=pg,service_health=h,recipe_sha256=sha(R/'recipe.json'),at=time.time()))
  sys.path.insert(0,str(R/'code'))
  # A PostgreSQL DiskFull response proves the read-only statement failed. Route
  # only explicit spill/shared-memory exhaustion through the existing censored
  # resource-error penalty; keep connection-loss outcomes unresolved.
  sys.path.insert(0,'/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/batch_code')
  import re,psycopg,query_resource_recovery as qrr
  _resource_limit_error=qrr.resource_limit_error
  def _bolt_diskfull_resource_limit(exc):
   if isinstance(exc,psycopg.errors.DiskFull):
    message=str(exc).splitlines()[0]
    if (re.fullmatch(r'could not write to file "pg_tblspc/[0-9]+/PG_[0-9]+_[0-9]+/pgsql_tmp/pgsql_tmp[0-9]+(?:\.[^/\"]+)*(?:/[^\"]+)?": No space left on device',message)
        or re.fullmatch(r'could not resize shared memory segment "/PostgreSQL\.[0-9]+" to [0-9]+ bytes: No space left on device',message)):
     return 'postgres_temporary_storage_exhausted'
   return _resource_limit_error(exc)
  qrr.resource_limit_error=_bolt_diskfull_resource_limit
  import run_lolbo as runner
  runner.ROOT=R
  native_oracle=runner.oracle
  def audited_oracle(task):
   evaluate=native_oracle(task)
   def measure(plan):
    started=time.time();result=evaluate(plan)
    return dict(result,evaluation_provenance=dict(host=a.host,hostname=socket.gethostname(),db_port=s['db_port'],optimizer_cpu=s['optimizer_cpu'],postgres_cpus=s['postgres_cpus'],started=started,finished=time.time(),plan_sha256=hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()))
   return measure
  runner.oracle=audited_oracle
  from random_feasible_fallback import install
  install(runner,a.task,R)
  # Stop at durable round boundaries; never interrupt a scored statement.
  def stop(*args):(R/'worker_pauses'/a.task).parent.mkdir(exist_ok=True);(R/'worker_pauses'/a.task).touch()
  signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
  # Dedicated task markers avoid stopping unrelated workers.
  started=time.time()
  try:runner.run_task(a.task,max_rounds=a.max_rounds)
  finally:atomic(folder/'executions'/('segment_'+str(os.getpid())+'_'+str(ticks(os.getpid()))+'.json'),dict(task=a.task,pid=os.getpid(),host=a.host,slot=a.slot,started=started,finished=time.time(),complete=(folder/'complete.json').exists()))
def failed_or_complete(t):return any((R/'runs'/t/x).exists() for x in ['complete.json','failed.json'])
def host(a):
 c=verify();h=read(R/'allocation.json')['hosts'][a.host];live={};stopping=[False]
 def stop(*_):stopping[0]=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 with lock(R/'locks'/f'{a.host}.host.lock'):
  atomic(R/'processes'/f'{a.host}.host.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid()),hostname=socket.gethostname(),at=time.time()))
  while True:
   halt=stopping[0] or (R/'STOP').exists() or (R/'PAUSE').exists()
   for i,d in list(live.items()):
    rc=d['proc'].poll()
    if rc is None:continue
    task=d['task'];folder=R/'runs'/task
    if not (folder/'complete.json').exists() and not halt:
     atomic(folder/'failed.json',dict(task=task,host=a.host,slot=i,exit_code=rc,manual_review_required=True,at=time.time()))
    d['claim'].close();del live[i]
   if halt and not live:break
   if not halt:
    for s in h['slots']:
     i=s['slot']
     if i in live or not (R/'infrastructure'/f'{a.host}.w{i:02}.json').exists():continue
     try:probe=lock(Path(s['pgdata'])/'.bolt_cpu_use.lock')
     except BlockingIOError:continue
     probe.close()
     headroom=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
     if headroom<(h['reserve_gib']+4*(len(live)+1))*2**30:break
     chosen=None
     for t in c['tasks']:
      if failed_or_complete(t) or (R/'worker_pauses'/t).exists():continue
      try:claim=lock(R/'claims'/f'{t}.lock')
      except BlockingIOError:continue
      if failed_or_complete(t):claim.close();continue
      chosen=t;break
     if chosen is None:break
     folder=R/'runs'/chosen;folder.mkdir(parents=True,exist_ok=True)
     cmd=[PY,'-u',str(R/'runtime.py'),'task','--host',a.host,'--slot',str(i),'--task',chosen]
     with (folder/'worker.log').open('ab') as f:p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=env(s))
     record=dict(task=chosen,host=a.host,slot=i,pid=p.pid,start_ticks=ticks(p.pid),optimizer_cpu=s['optimizer_cpu'],postgres_cpus=s['postgres_cpus'],db_port=s['db_port'],at=time.time())
     atomic(folder/'process.json',record);live[i]=dict(task=chosen,proc=p,claim=claim,record=record)
   atomic(R/'dispatch'/f'{a.host}.json',dict(host=a.host,status='draining' if halt else 'running',at=time.time(),live=[d['record'] for d in live.values()]))
   if not live and all(failed_or_complete(t) for t in c['tasks']):break
   time.sleep(5)
  atomic(R/'dispatch'/f'{a.host}.json',dict(host=a.host,status='finished',at=time.time(),live=[]))
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['provision','tunnel','task','host']);p.add_argument('--host',required=True);p.add_argument('--slot',type=int);p.add_argument('--task');p.add_argument('--max-rounds',type=int);a=p.parse_args()
 (R/'logs').mkdir(exist_ok=True)
 globals()[dict(task='run_task').get(a.mode,a.mode)](a)
if __name__=='__main__':main()
