import json,os,shutil,sys
import psycopg
for port in map(int,sys.argv[1:]):
 try:
  with psycopg.connect(host='127.0.0.1',port=port,dbname='imdb',user='imdb',password='imdb',connect_timeout=5,autocommit=True) as c:
   row=c.execute("select current_setting('temp_tablespaces'),current_setting('temp_file_limit'),(select usesuper from pg_user where usename=current_user)").fetchone()
   ts=c.execute("select spcname, pg_tablespace_location(oid) from pg_tablespace order by spcname").fetchall()
   db=c.execute("select pg_get_userbyid(datdba) from pg_database where datname='imdb'").fetchone()
   print(json.dumps(dict(port=port,temp=row[0],limit=row[1],super=row[2],db_owner=db[0],tablespaces=ts)))
 except Exception as e:print(json.dumps(dict(port=port,error=repr(e))))
print(json.dumps(dict(shm=shutil.disk_usage('/dev/shm')._asdict(),data=shutil.disk_usage('/root/data')._asdict())))
