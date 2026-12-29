from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,time,urllib.request
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
kind=sys.argv[1] if len(sys.argv)>1 else 'query'
def one(p):
 d=json.loads(p.read_text())
 try:
  h=json.load(urllib.request.urlopen('http://127.0.0.1:%d/health'%d['port'],timeout=3))
  if kind=='query':assert h['status']=='ready' and h['pid']==d['pid'] and h['checkpoint_sha256']=='83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1'
  return dict(port=d['port'],ready=True,health=h)
 except Exception as e:return dict(port=d['port'],ready=False,error=str(e))
with ThreadPoolExecutor(max_workers=16) as ex:rows=list(ex.map(one,sorted(OP.glob(kind+'??.json'))))
out=dict(at=time.time(),kind=kind,count=len(rows),ready=sum(x['ready'] for x in rows),rows=rows)
(OP/(kind+'_health.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(count=out['count'],ready=out['ready'],unready=[x for x in rows if not x['ready']])))
