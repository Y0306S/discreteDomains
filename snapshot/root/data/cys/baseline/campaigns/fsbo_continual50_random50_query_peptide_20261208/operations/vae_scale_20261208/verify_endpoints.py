"""Verify expanded author pool through the actual per-host forwards."""
from pathlib import Path
import json,sys,time,urllib.request,concurrent.futures
OP=Path(__file__).resolve().parent;R=OP.parents[1]
host=sys.argv[1];extra=int(sys.argv[2]);base={'Controller':27900,'LLMOptimizer3':27300,'LLMOptimizer4':28900,'LLMOptimizer5':28900}[host]
def one(i):
 url='http://127.0.0.1:%d'%(base+i);d=json.load(urllib.request.urlopen(url+'/health',timeout=15))
 assert d['checkpoint_sha256']=='83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1'
 assert d['status']=='ready' and d['errors']==0
 return dict(url=url,pid=d['pid'],checkpoint_sha256=d['checkpoint_sha256'])
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:rows=list(ex.map(one,range(extra)))
result=dict(passed=True,host=host,extra=extra,at=time.time(),endpoints=rows)
(OP/(host+'.endpoints.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(host=host,passed=True,endpoints=len(rows))))
