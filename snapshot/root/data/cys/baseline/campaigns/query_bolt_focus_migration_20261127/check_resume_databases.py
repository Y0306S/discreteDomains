"""Read-only checks of existing worker databases before explicit resumption."""
import sys
from common import *
sys.path.insert(0,str(OPS))
import fleet
import psycopg2

require_host('LLMOptimizer4')
results=[]
for spec in load(ROOT/'placement.json')['workers'][:9]:
    record=load(ROOT/'processes'/f'sql{spec["slot"]:02}.json')
    assert not alive(record),'Worker already active'
    check=fleet.database_check(spec)
    with psycopg2.connect(host='127.0.0.1',port=spec['db_port'],dbname='imdb',user='imdb',password='imdb',connect_timeout=5) as conn:
        with conn.cursor() as cursor:
            cursor.execute('SHOW temp_tablespaces');temp=cursor.fetchone()[0]
            cursor.execute('SELECT spcname,pg_tablespace_location(oid) FROM pg_tablespace')
            tablespaces=cursor.fetchall()
    results.append(dict(slot=spec['slot'],port=spec['db_port'],database=check,temp_tablespaces=temp,tablespaces=tablespaces))
atomic(ROOT/'random_fallback_20261129/database_checks.json',dict(host='LLMOptimizer4',workers=results,at=time.time()))
print(json.dumps(results))
