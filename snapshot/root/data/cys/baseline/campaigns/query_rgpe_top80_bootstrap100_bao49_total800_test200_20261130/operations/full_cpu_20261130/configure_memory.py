"""Move parallel-query DSM from a full tmpfs to RAM-backed System V shared memory."""
import argparse,shlex,sys
from pathlib import Path
OP=Path(__file__).resolve().parent;ROOT=OP.parents[1];sys.path.insert(0,str(ROOT))
from common import *
PG=Path('/root/data/cys/envs/pg16/bin')
AS=['setpriv','--reuid=10000','--regid=10000','--clear-groups']


def configure(spec):
 import psycopg2
 lease=lock(BOLT/'services'/('slot%s.lock'%spec['slot']))
 try:
  path=OP/spec['host']/'memory_configuration'/('slot%02d.json'%spec['slot'])
  with psycopg2.connect(host='127.0.0.1',port=spec['db_port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=5) as conn:
   with conn.cursor() as q:
    q.execute('SHOW data_directory');assert q.fetchone()[0]==spec['pgdata']
    q.execute("SELECT count(*) FROM pg_stat_activity WHERE datname=current_database() AND pid<>pg_backend_pid() AND state='active'");assert q.fetchone()[0]==0
    q.execute('SHOW dynamic_shared_memory_type');prior=q.fetchone()[0]
    q.execute("SELECT enumvals FROM pg_settings WHERE name='dynamic_shared_memory_type'");assert 'sysv' in q.fetchone()[0]
  if prior!='sysv':
   data=Path(spec['pgdata']);original=shlex.split((data/'postmaster.opts').read_text());opts=original[1:]
   env=dict(os.environ,LD_LIBRARY_PATH='/root/data/cys/envs/pg16/lib')
   for phase,command in [('stop',AS+[str(PG/'pg_ctl'),'-D',str(data),'-m','fast','-w','-t','60','stop']),
     ('start',AS+['taskset','-c',','.join(map(str,spec['postgres_cpus'])),str(PG/'pg_ctl'),'-D',str(data),
      '-l',str(data/'rgpe_sysv.log'),'-o',shlex.join(opts+['-c','dynamic_shared_memory_type=sysv']),'-w','-t','90','start'])]:
    log=OP/spec['host']/'memory_configuration'/('slot%02d_%s.log'%(spec['slot'],phase));log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True,env=env,cwd='/tmp',timeout=120)
  with psycopg2.connect(host='127.0.0.1',port=spec['db_port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=5) as conn:
   with conn.cursor() as q:
    q.execute('SHOW dynamic_shared_memory_type');assert q.fetchone()[0]=='sysv'
    q.execute("LOAD 'pg_hint_plan'");q.execute('SELECT count(*) FROM title');assert q.fetchone()[0]==2528312
  atomic(path,dict(slot=spec['slot'],spec=spec,prior_type=prior,current_type='sysv',
   reason='Keep parallel-query shared memory in RAM without exhausting /dev/shm filesystem',at=time.time()))
  return True
 finally:lease.close()


def main():
 p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('--slot',type=int);a=p.parse_args()
 if socket.gethostname()!=HOSTNAMES[a.host]:raise RuntimeError('Wrong host')
 specs=[s for s in load(OP/'allocation.json')['workers'] if s['host']==a.host and (a.slot is None or s['slot']==a.slot)]
 pending=list(specs);started=time.time()
 while pending:
  remaining=[]
  for s in pending:
   try:configure(s)
   except BlockingIOError:remaining.append(s)
  pending=remaining
  atomic(OP/a.host/'memory_configuration/status.json',dict(total=len(specs),pending_slots=[s['slot'] for s in pending],at=time.time()))
  if pending:
   if time.time()-started>1800:raise RuntimeError('Workers have not yielded databases within 30 minutes')
   time.sleep(5)
 atomic(OP/a.host/'memory_configuration/complete.json',dict(slots=[s['slot'] for s in specs],at=time.time()))
 print('MEMORY CONFIGURATION READY',a.host,len(specs),flush=True)

if __name__=='__main__':main()
