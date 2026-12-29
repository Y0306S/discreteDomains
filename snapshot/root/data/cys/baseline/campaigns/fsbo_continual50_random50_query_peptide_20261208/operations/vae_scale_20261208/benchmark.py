"""Identical recorded latent requests, 20 concurrent clients; inference only."""
from pathlib import Path
import sys,json,time,hashlib,concurrent.futures,urllib.request,argparse
import numpy as np
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'code'))
from common import read,atomic
from campaign_query_vae import QueryVAEBackend
parser=argparse.ArgumentParser();parser.add_argument('--extra',type=int,default=8);a=parser.parse_args()
cfg=read(R/'config.json');old=Path(cfg['predecessor']);initial=read(old/'query/initialization.json')
tasks=cfg['domains']['query']['groups'][0][:20];requests=[]
for task in tasks:
 rows=initial[task]['rows'];z=np.array([x['z'] for x in rows[:10]])
 rng=np.random.RandomState(123);span=np.array(cfg['domains']['query']['upper'])-np.array(cfg['domains']['query']['lower'])
 z=z+rng.uniform(-.05,.05,(10,64))*span
 fallback=min((x for x in rows if not x['censored']),key=lambda x:x['runtime'])['plan']
 requests.append(dict(task=task,z=z.tolist(),fallback=fallback))
atomic(OP/'benchmark_requests.json',requests)
base=read(R/'services/Controller.query_pool.json')
base['workers']=[dict(url='http://127.0.0.1:%d'%(25900+i)) for i in range(24)]
results={}
for name,extra in [('baseline24',0),('expanded%d'%(24+a.extra),a.extra)]:
 manifest=dict(base,workers=base['workers']+[dict(url='http://127.0.0.1:%d'%(27900+i)) for i in range(extra)])
 manifestpath=OP/(name+'.pool.json');atomic(manifestpath,manifest)
 def one(req):
  client=QueryVAEBackend(manifestpath,req['task'],req['fallback']);t=time.monotonic();rows=client.decode(req['z'],seed=777)
  assert len(rows)==10
  return dict(task=req['task'],seconds=time.monotonic()-t,metrics=client.metrics,fallbacks=sum(x['fallback'] for x in rows),
   rows=rows)
 t=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:rows=list(ex.map(one,requests))
 duration=time.monotonic()-t;metrics=[m for x in rows for m in x['metrics']]
 summary=dict(replicas=24+extra,seconds=duration,vectors=200,vectors_per_second=200/duration,max_task_seconds=max(x['seconds'] for x in rows),
  queue_seconds=sum(x.get('timing',{}).get('queue_seconds',0) for x in metrics),execution_seconds=sum(x.get('timing',{}).get('execution_seconds',0) for x in metrics),
  failovers=sum(x['attempt'] for x in metrics),results=rows)
 results[name]=summary;atomic(OP/('benchmark_'+name+'.json'),summary)
 print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
report=dict(passed=True,at=time.time(),inference_only=True,requests_sha256=hashlib.sha256((OP/'benchmark_requests.json').read_bytes()).hexdigest(),results=results,
 throughput_ratio=results['expanded%d'%(24+a.extra)]['vectors_per_second']/results['baseline24']['vectors_per_second'])
atomic(OP/('comparison%d.json'%(24+a.extra)),report);print(json.dumps(dict(throughput_ratio=report['throughput_ratio'])))
