"""20 concurrent ten-vector tasks; no SQL or APEX calls."""
from pathlib import Path
import sys,json,time,pickle
from concurrent.futures import ThreadPoolExecutor
import numpy as np
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,atomic
from campaign_query_vae import QueryVAEBackend
from query_fsbo_eval import canonical_context,peptide_turbo
cfg=read(r/'config.json');old=Path(cfg['predecessor']);tasks=[]
peptide_turbo(read(old/'query/group1/recipe.json'))
for task in cfg['domains']['query']['groups'][0]:
 p=old/'query/group1/runs'/task/'state.pkl'
 if p.exists():tasks.append((task,p))
 if len(tasks)==20:break
assert len(tasks)==20
started=time.monotonic()
def one(pair):
 task,path=pair
 with path.open('rb') as f:state=pickle.load(f)
 # Measured query features plus bounded perturbation within the production
 # trust-region scale approximate proposal requests, including invalid decodes.
 low=np.array(cfg['domains']['query']['lower']);span=np.array(cfg['domains']['query']['upper'])-low
 rng=np.random.RandomState(123);z=np.array(state['features'][:10])+rng.uniform(-.05,.05,(10,64))*span
 pool=read(old/'query/initialization.json')[task]['rows']
 fallback=min((x for x in pool if not x['censored']),key=lambda x:x['runtime'])['plan']
 client=QueryVAEBackend(str(r/'services/Controller.query_pool.json'),task,fallback)
 t=time.monotonic();decoded=client.decode(z.tolist(),seed=777)
 _,canonical,crossjoin=canonical_context(Path(cfg['domains']['query']['native']),task)
 assert len(decoded)==10
 for row in decoded:
  assert not crossjoin(canonical(row['plan']))
 return dict(task=task,seconds=time.monotonic()-t,rows=len(decoded),fallbacks=sum(x['fallback'] for x in decoded),
  max_retries=max(x['decode_retries'] for x in decoded),metrics=client.metrics)
try:
 with ThreadPoolExecutor(max_workers=20) as ex:results=list(ex.map(one,tasks))
 report=dict(passed=True,tasks=len(results),vectors=sum(x['rows'] for x in results),total_seconds=time.monotonic()-started,
  max_task_seconds=max(x['seconds'] for x in results),bounded_inference_failovers=sum(sum(m['attempt'] for m in x['metrics']) for x in results),
  no_sql_or_apex_calls=True,results=results)
except Exception:
 import traceback
 report=dict(passed=False,error=traceback.format_exc(),seconds=time.monotonic()-started)
atomic(r/'validation/inference_load.json',report);print(json.dumps({k:v for k,v in report.items() if k!='results'}))
if not report['passed']:sys.exit(1)
