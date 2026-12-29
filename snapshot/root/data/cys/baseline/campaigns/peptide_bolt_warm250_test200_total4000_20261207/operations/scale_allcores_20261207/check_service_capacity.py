from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'));import task as runner
from mindware.domains.protein.peptide_rpc import RemoteObjective
from types import SimpleNamespace
import torch
recipe=runner.verify(ROOT)
weights=torch.load(recipe['vae'],map_location='cpu',weights_only=False)
clients=[]
try:
 for i in range(16):
  c=RemoteObjective(SimpleNamespace(vae_forward=None),'http://127.0.0.1:22760','scale_capacity_check_'+str(i));clients.append(c)
  c.request(dict(op='weights',version='test',weights=weights))
 result=clients[0].request(dict(op='encode',version='test',seed=1,sequences=[recipe['references']['pep_104']]))
 assert 'z' in result and torch.isfinite(result['z']).all()
 report=dict(passed=True,at=time.time(),concurrent_task_banks=16,first_bank_retained_after_15_other_tasks=True,oracle_calls=0)
 runner.bo.atomic_json(Path(__file__).resolve().parent/'service_capacity_check.json',report);print(json.dumps(report))
finally:
 for c in clients:c.close()
