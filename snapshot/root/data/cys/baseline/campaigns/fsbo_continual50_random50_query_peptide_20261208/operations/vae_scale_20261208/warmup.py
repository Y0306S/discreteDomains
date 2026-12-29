from pathlib import Path
import json,urllib.request,sys,time,concurrent.futures
import numpy as np
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
pool=json.loads((R/'query/initialization.json').read_text());task=next(iter(pool));plans=[x['plan'] for x in pool[task]['plans'][:2]]
manifest=json.loads((R/'services/Controller.query_pool.json').read_text());token=Path(manifest['token_file']).read_text().strip();count=int(sys.argv[1])
def request(port,value):
 req=urllib.request.Request('http://127.0.0.1:%d/inference'%port,data=json.dumps(value).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
 with urllib.request.urlopen(req,timeout=120) as r:d=json.load(r)
 assert 'error' not in d,d
 return d
reference=np.asarray(request(25900,dict(op='encode_mean',plans=plans,seed=123))['z'])
def one(i):
 port=27900+i;t=time.monotonic();z=np.asarray(request(port,dict(op='encode_mean',plans=plans,seed=123))['z']);error=float(np.max(np.abs(z-reference)));assert error<1e-5
 decoded=request(port,dict(op='decode',z=[z[0].tolist()],task=task,fallback=plans[0],seed=777))['rows'];assert len(decoded)==1
 return dict(port=port,seconds=time.monotonic()-t,max_encode_error=error)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:rows=list(ex.map(one,range(count)))
report=dict(passed=True,replicas=count,at=time.time(),task=task,results=rows,oracle_calls=0)
(OP/'warmup.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=True,replicas=count,max_encode_error=max(x['max_encode_error'] for x in rows))))
