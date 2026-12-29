"""Update operational endpoint pools only after a fully drained boundary."""
from pathlib import Path
import sys,json,hashlib,time,argparse
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'code'))
from common import read,sha,atomic
p=argparse.ArgumentParser();p.add_argument('--extra',type=int,required=True);a=p.parse_args()
assert (R/'STOP').exists()
for host in ['Controller','LLMOptimizer3','LLMOptimizer4','LLMOptimizer5']:
 d=read(R/'dispatch'/(host+'.json'));assert d['status']=='finished' and not d['live'],host
assert not list((R/'query/random_initialization').glob('*/oracle_unknown.json')),'Unresolved initialization SQL'
assert not list((R/'query/group1/runs').glob('*/oracle_unknown.json')),'Unresolved acquisition SQL'
assert not list((R/'query/group1/runs').glob('*/failed.json')),'Failed task requires separate review'
comparison=read(OP/('comparison%d.json'%(24+a.extra)));assert comparison['passed']
assert comparison['results']['expanded%d'%(24+a.extra)]['failovers']==0
before=OP/'before';before.mkdir(exist_ok=True)
for path in [R/'config.json',R/'READY.json']+list((R/'services').glob('*.query_pool.json')):
 dest=before/path.name
 if not dest.exists():dest.write_bytes(path.read_bytes())
# Pin updates apply solely to operational routing. Existing recipe/plan/model
# identities remain byte-identical, allowing checkpoint/receipt reuse.
cfg=read(R/'config.json')
for host,base,extra in [('Controller',25900,27900),('LLMOptimizer3',23300,27300),('LLMOptimizer4',26900,28900),('LLMOptimizer5',26900,28900)]:
 path=R/'services'/(host+'.query_pool.json');v=read(path)
 v['workers']=[dict(url='http://127.0.0.1:%d'%(base+i)) for i in range(24)]+[dict(url='http://127.0.0.1:%d'%(extra+i)) for i in range(a.extra)]
 atomic(path,v);cfg['pins'][str(path)]=sha(path)
atomic(R/'config.json',cfg)
gate=read(R/'READY.json');gate['config_sha256']=sha(R/'config.json');gate['checks'][str(OP/('comparison%d.json'%(24+a.extra)))]=sha(OP/('comparison%d.json'%(24+a.extra)))
gate['operational_vae_expansion']=dict(at=time.time(),replicas=24+a.extra,scientific_recipe_unchanged=True)
atomic(R/'READY.json',gate)
atomic(OP/'rollout.json',dict(at=time.time(),replicas=24+a.extra,config_sha256=sha(R/'config.json'),
 recipes={str(p):sha(p) for p in list((R/'query').glob('group*/recipe.json'))+list((R/'peptide').glob('group*/recipe.json'))},
 random_plan_pool_sha256=sha(R/'query/initialization.json'),pending_acquisition_batches=len(list((R/'query/group1/runs').glob('*/pending.pkl'))),
 initialized_pools=len(list((R/'query/random_initialization').glob('*/complete.json'))),
 sql_receipts=len(list((R/'query/random_initialization').glob('*/item*.json'))),no_unknown_sql=True))
print(json.dumps(dict(replicas=24+a.extra,config_sha256=gate['config_sha256'])))
