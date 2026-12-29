#!/usr/bin/env python3
import argparse, fcntl, json, os, pathlib, time
import psycopg
from psycopg import sql
P=pathlib.Path('/root/data/cys/baseline/campaigns/bolt_online_cumulative50_qwen35_20261222/cohort2/query/evaluation')
BASE=P/'operations'/'disk_temp_tablespaces'
ap=argparse.ArgumentParser();ap.add_argument('--host',required=True);ap.add_argument('--apply',action='store_true');a=ap.parse_args()
alloc=json.loads((P/'allocation.json').read_text());slots=alloc['hosts'][a.host]['slots'];records=[]
for s in slots:
 port=s['db_port'];data=pathlib.Path(s['pgdata']);
 lockpath=data/'.bolt_cpu_use.lock'; lockpath.parent.mkdir(parents=True,exist_ok=True)
 with lockpath.open('a') as lf:
  fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with psycopg.connect(host='127.0.0.1',port=port,dbname='imdb',user='imdb',password='imdb',connect_timeout=10,autocommit=True) as c:
   clients=c.execute("select pid,state,application_name from pg_stat_activity where backend_type='client backend' and pid<>pg_backend_pid()").fetchall()
   if clients: raise RuntimeError(f'Unexpected live DB clients on {a.host}:{port}: {clients}')
   old_temp,limit,data_dir=c.execute("select current_setting('temp_tablespaces'),current_setting('temp_file_limit'),current_setting('data_directory')").fetchone()
   c.execute('SET default_transaction_read_only = off')
   tsname='bolt_disk_tmp'
   path=pathlib.Path(s['disk_temp_tablespace_dir'])
   if a.apply:
    path.mkdir(parents=True,exist_ok=True);os.chown(path,10000,10000);path.chmod(0o700)
    exists=c.execute('select pg_tablespace_location(oid) from pg_tablespace where spcname=%s',(tsname,)).fetchone()
    if exists is None:c.execute(sql.SQL('CREATE TABLESPACE {} LOCATION {}').format(sql.Identifier(tsname),sql.Literal(str(path))))
    elif pathlib.Path(exists[0])!=path:raise RuntimeError(f'Tablespace name collision at {a.host}:{port}: {exists[0]}')
    c.execute(sql.SQL('ALTER DATABASE imdb SET temp_tablespaces = {}').format(sql.Literal(tsname)))
  record=dict(host=a.host,port=port,old_temp_tablespaces=old_temp,temp_file_limit=limit,data_directory=data_dir,tablespace=tsname,path=str(path),applied=a.apply,at=time.time())
  records.append(record)
  print(json.dumps(record),flush=True)
out=BASE/f'{a.host}.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(host=a.host,records=records,applied=a.apply,at=time.time()),indent=2)+'\n')
