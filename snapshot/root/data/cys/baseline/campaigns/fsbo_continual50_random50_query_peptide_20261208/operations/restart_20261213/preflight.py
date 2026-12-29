from pathlib import Path
import json,sys,time,urllib.request,socket
from concurrent.futures import ThreadPoolExecutor
r=Path(__file__).resolve().parents[2];sys.path.insert(0,str(r/'code'))
from common import read,atomic,verify_pins,available
import psycopg
host=sys.argv[1];c=verify_pins();assert socket.gethostname()==c['hosts'][host]['hostname']
dbs=[]
for i in range(len(c['hosts'][host]['groups'])):
 p=read(r/'infrastructure'/('%s.w%02d.json'%(host,i)))
 pid=int((Path(p['pgdata'])/'postmaster.pid').read_text().splitlines()[0])
 assert str(p['pgdata']) in Path('/proc',str(pid),'cmdline').read_bytes().decode().split(chr(0))
 with psycopg.connect(host='127.0.0.1',port=p['port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=8,autocommit=True) as db:
  db.execute("LOAD 'pg_hint_plan'")
  assert db.execute('SHOW temp_file_limit').fetchone()[0]=='2GB'
  assert db.execute('SHOW default_transaction_read_only').fetchone()[0]=='on'
  assert db.execute('SELECT 1').fetchone()[0]==1
 dbs.append(p['port'])
pool=read(r/'services'/(host+'.query_pool.json'))
def check(w):
 h=json.load(urllib.request.urlopen(w['url']+'/health',timeout=15))
 assert h['status']=='ready' and h['checkpoint_sha256']==c['domains']['query']['vae_sha256']
 return w['url']
with ThreadPoolExecutor(max_workers=16) as ex:services=list(ex.map(check,pool['workers']))
result=dict(passed=True,host=host,databases=dbs,healthy_author_vae_services=len(services),available_gib=available()/2**30,at=time.time())
atomic(Path(__file__).parent/(host+'.preflight.json'),result);print(json.dumps(result))
