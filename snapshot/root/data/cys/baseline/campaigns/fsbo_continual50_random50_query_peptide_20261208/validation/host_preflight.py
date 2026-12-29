import json,sys,time,socket,os,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,atomic,available,ticks
import psycopg
host=sys.argv[1];c=read(r/'config.json');hs=c['hosts'][host];assert socket.gethostname()==hs['hostname']
old=Path(c['predecessor']);assert (old/'STOP').exists()
oldlive=[]
for d in Path('/proc').iterdir():
 if not d.name.isdigit():continue
 try:
  args=(d/'cmdline').read_bytes().decode().split('\0')
  if str(old/'code/worker.py') in args or str(old/'code/model.py') in args:oldlive.append(d.name)
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
assert not oldlive,oldlive
dbs=[]
for i in range(len(hs['groups'])):
 d=read(r/'infrastructure'/('%s.w%02d.json'%(host,i)));pg=Path(d['pgdata'])
 pid=int((pg/'postmaster.pid').read_text().splitlines()[0]);cmd=Path('/proc',str(pid),'cmdline').read_bytes().decode().split('\0')
 assert str(pg) in cmd and 'postgres' in cmd[0]
 with psycopg.connect(host='127.0.0.1',port=d['port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=10,autocommit=True) as db:
  db.execute("LOAD 'pg_hint_plan'")
  count=db.execute('SELECT count(*) FROM title').fetchone()[0];assert count==2528312
  assert db.execute('SHOW default_transaction_read_only').fetchone()[0]=='on'
  assert db.execute('SHOW temp_file_limit').fetchone()[0]=='2GB'
 dbs.append(dict(port=d['port'],pgdata=str(pg),pid=pid,start_ticks=ticks(pid),title_count=count))
pool=read(r/'services'/(host+'.query_pool.json'))
def health(w):
 d=json.load(urllib.request.urlopen(w['url']+'/health',timeout=30));assert d['checkpoint_sha256']==c['domains']['query']['vae_sha256'];assert d['status']=='ready'
 return dict(url=w['url'],pid=d['pid'],sha=d['checkpoint_sha256'],errors=d['errors'])
with ThreadPoolExecutor(max_workers=24) as ex:services=list(ex.map(health,pool['workers']))
peptide=[]
for i in range(4):
 port=(22860 if host in ['Controller','LLMOptimizer3'] else 23860)+i
 d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=30))
 assert d['vae_sha256']==c['domains']['peptide']['vae_sha256']
 peptide.append(dict(port=port,health=d))
quota=Path('/sys/fs/cgroup/cpu.max').read_text().split();quota_cores=int(quota[0])/int(quota[1]);assert quota_cores==hs['quota']
assert set(sum(hs['groups'],[])+hs.get('support',[]))==set(range(hs['quota']))
result=dict(passed=True,host=host,at=time.time(),old_live_workers=oldlive,databases=dbs,query_services=services,peptide_services=peptide,quota_cores=quota_cores,available_gib=available()/2**30)
atomic(r/'validation'/(host+'.preflight.json'),result)
print(json.dumps(dict(host=host,passed=True,databases=len(dbs),query_services=len(services),peptide_services=len(peptide),cores=quota_cores)))
