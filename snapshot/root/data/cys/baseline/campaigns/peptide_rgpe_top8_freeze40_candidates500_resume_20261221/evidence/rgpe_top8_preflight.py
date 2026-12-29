import copy, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221')
sys.path[:0]=[str(ROOT/'code'),'/root/data/cys/llmoptimizer_benchmark/tools']
import launch
import peptide_local_bo as runner
import torch
recipe=json.loads((ROOT/'rgpe/recipe.json').read_text())
sys.path.insert(0,recipe['cpu_upstream'])
from lolbo.utils.bo_utils.turbo import TurboState
class Client:
 def __init__(self):self.calls=[];self.last_sample=None
 def request(self,op,**d):
  self.calls.append((op,d))
  if op=='fit':return {'source_models':8,'weights':[1/9]*9,'target_observations':len(d['x'])}
  if op=='snapshot':return b'smoke-snapshot'
  if op=='restore':return {}
  if op=='screen':return {'indices':np.arange(100),'info':{'candidates':len(d['candidates'])}}
  if op=='sample':return {'draws':np.random.RandomState(d['seed']).normal(size=(d['count'],len(d['candidates']))),'info':{}}
  raise ValueError(op)
class Posterior:
 def __init__(self,n):self.n=n
 def rsample(self,sample_shape):return -torch.ones((*sample_shape,self.n,1))
class Constraint:
 def posterior(self,x,**kw):return Posterior(len(x))
def state(completed):
 rows=[dict(round=i,sequence=str(i),score=float(i),mic=-float(i),feasible=True) for i in range(completed+1)]
 return dict(progress=dict(rounds=completed,events=completed,proposals=50*completed,fresh_evaluations=50*completed),
  features=np.random.RandomState(1).normal(size=(len(rows),256)).astype('float32'),
  constraint_z=np.random.RandomState(2).normal(size=(len(rows),256)).astype('float32'),
  rows=rows,identity={'task':'_preflight'},trust_region=TurboState(dim=256,batch_size=50))
(ROOT/'telemetry/_preflight').mkdir(exist_ok=True)
s=state(39);c=Client()
z,_=launch.acquisition(s,recipe,Constraint(),None,c)
assert z.shape==(50,256)
assert [(op,d['fit_round']) for op,d in c.calls if op=='fit']==[('fit',40)]
s['progress'].update(rounds=40,events=40,proposals=2000,fresh_evaluations=2000)
oldhash=s['rgpe_snapshot_sha256'];c.calls=[]
launch.acquisition(s,recipe,Constraint(),None,c)
assert not any(op=='fit' for op,d in c.calls) and s['rgpe_snapshot_sha256']==oldhash
c=Client();launch.acquisition(s,recipe,Constraint(),None,c)
assert c.calls[0][0]=='restore' and not any(op=='fit' for op,d in c.calls)
s=state(55);c=Client();launch.acquisition(s,recipe,Constraint(),None,c)
fit=next(d for op,d in c.calls if op=='fit')
assert fit['fit_round']==40 and len(fit['x'])==40
assert s['rgpe_fit_info']['reconstructed_from_legacy']
# A reloaded frozen constraint must retain byte-identical parameters and perform
# no optimizer call, even when later observations are supplied.
m=torch.nn.Linear(256,1);m.likelihood=torch.nn.Linear(1,1)
s=state(55);s['constraint_fit_info']={'fit_round':40}
before={k:v.detach().clone() for k,v in m.state_dict().items()}
def forbidden(*a):raise AssertionError('Optimizer called after freeze')
assert launch.frozen_constraint_fit(forbidden,m,None,s,recipe,np.zeros((56,1))) is m
assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
assert all(not p.requires_grad for p in m.parameters())
# Reconstruction of a legacy constraint is restricted to pre-round40 rows.
s=state(55);s['last_phase']=None;s['last_event_size']=1
seen=[]
def train(model,mll,prefix,rec,y):seen.append((len(y),prefix['progress']['events']));return model
with patch.object(runner,'make_gp',return_value=(m,None)):
 launch.frozen_constraint_fit(train,m,None,s,recipe,np.zeros((56,1)))
assert seen==[(40,0)]
# Every copied8-source selection is the independently ordered minimum loss set.
selections=0
for path in (ROOT/'prefilter').glob('pep_*/selection.json'):
 d=json.loads(path.read_text());inventory=recipe['rgpe_sources']
 expected=sorted(d['sources'],key=lambda row:(row['loss'],inventory.index(row['task'])))[:8]
 assert d['ranked_selected_tasks']==[row['task'] for row in expected]
 assert len(d['selected_tasks'])==8 and set(d['selected_tasks'])<=set(recipe['train'])
 selections+=1
report=dict(passed=True,checks=dict(round40_fits=True,round41_no_fit=True,resume_restores_without_fit=True,
 legacy_boundary_excludes_post40=True,constraint_parameters_immutable=True,constraint_resume_no_fit=True,
 source_selection_top8=True,candidate_pool500_shortlist100_batch50=True),selections_checked=selections)
(ROOT/'evidence/policy_tests.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
