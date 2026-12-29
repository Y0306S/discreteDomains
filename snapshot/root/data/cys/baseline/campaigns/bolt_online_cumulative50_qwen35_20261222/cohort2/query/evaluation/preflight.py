import json,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R));sys.path.insert(0,str(R/'code'))
import runtime,run_lolbo,warm20
run_lolbo.ROOT=R;c=runtime.verify();pool=json.load(open(c['pool_path']))['tasks'];rows=[]
for task in c['tasks']:
 original=run_lolbo.load_pool(task);extra=warm20.validated_additional(task,original,c)
 run_lolbo.valid_fallback(task,original);rows.append(dict(task=task,original=len(original),additional=len(extra)))
runtime.atomic(R/'operations/preflight.json',dict(tasks=rows,task_count=len(rows),valid=True,rounds=75,total_observations=800,author_vae_sha256=c['vae_sha256'],recipe_sha256=runtime.sha(R/'recipe.json'),sql_evaluations=0,at=time.time()))
print('Validated all50cohort inputs; authorVAE/budget/pins OK; noSQL issued',flush=True)
