import sys,json,time,tempfile,hashlib,random
from pathlib import Path
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import *
from scheduler import group_recipe
from query_fsbo_eval import query
from query_plan_codec import canonical_context
cfg=verify_pins();results={}
for domain,spec in cfg['domains'].items():
 tasks=sum(spec['groups'],[]);assert len(tasks)==len(set(tasks))==200 and all(len(g)==50 for g in spec['groups'])
 m=read(Path(spec['corpus'])/'manifest.json');assert not set(tasks)&set(m['fsbo_train_tasks']+m['fsbo_validation_tasks'])
 for group in (1,2,3):assert set(allowed_training(cfg,domain,group))==set(sum(spec['groups'][:group],[]))
 try:group_recipe(cfg,domain,2)
 except FileNotFoundError:pass
 else:raise AssertionError('Premature group promotion')
 p=group_recipe(cfg,domain,1);atomic(r/'validation'/domain/'recipe.json',read(p))
results['exact_tasks_cohorts_no_future_data_and_promotion_barrier']=True
for host,h in cfg['hosts'].items():
 cpus=sum(h['groups'],[])+h.get('support',[]);assert len(cpus)==len(set(cpus))==h['quota'] and set(cpus)==set(range(h['quota']))
assert sum(h['quota'] for h in cfg['hosts'].values())==188
results['188_core_allocation']=True
pools=read(r/'query/initialization.json');assert set(pools)==set(sum(cfg['domains']['query']['groups'],[]))
# Verify every plan, and regenerate several complete tasks independently from
# their recorded seeds to check the generator and artifact agree.
spec=cfg['domains']['query'];native=Path(spec['native']);sys.path.insert(0,str(native))
from codec.codec import AliasesCodec
from workload.workloads import get_workload_set
from random_plans import query_proposal
for n,(task,pool) in enumerate(pools.items()):
 context,canonical,crossjoin=canonical_context(native,task)
 assert len(pool['plans'])==len({tuple(x['plan']) for x in pool['plans']})==50
 assert pool['sql_sha256']==sha(query.sql_path(native,task))
 for row in pool['plans']:
  assert row['plan']==canonical(row['plan']) and not crossjoin(row['plan'])
 if n<3:
  definition=get_workload_set('CEB_3K').extract_query(query.sql_path(native,task).read_text(),task)
  codec=AliasesCodec(context.all_tables);rng=random.Random(pool['seed']);accepted=[];seen=set()
  for draw in range(pool['plans'][-1]['random_draw']):
   plan=canonical(query_proposal(definition,codec,rng)['plan']);key=tuple(plan)
   if key in seen or crossjoin(plan):continue
   accepted.append(dict(plan=plan,random_draw=draw+1));seen.add(key)
  assert accepted==pool['plans']
results['all_10000_random_plans_unique_valid_connected_and_seeds_reproduce']=True
assert sha(r/'peptide/initialization.json')==sha(Path(cfg['predecessor'])/'peptide/initialization.json')
results['peptide_exact_hf_initialization_unchanged']=True
# Source replay training code did not change. Preserve the earlier real six-
# step/reload evidence explicitly as inherited evidence, never as a new test.
old=Path(cfg['predecessor']);assert sha(r/'code/train.py')==sha(old/'code/train.py')
inherited={}
for domain in cfg['domains']:
 p=old/'validation'/(domain+'_training_resource_fix')/'status.json';d=read(p)
 assert d['status']=='complete' and d['reload_verified'] and d['step']==6
 inherited[domain]=dict(status=str(p),sha256=sha(p),unchanged_train_code_sha256=sha(r/'code/train.py'))
atomic(r/'validation/static.json',dict(passed=True,checks=results,inherited_source_training_evidence=inherited,at=time.time()))
print(json.dumps(results))
