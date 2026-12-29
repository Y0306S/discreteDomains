from pathlib import Path
import sys,json,hashlib,shutil,time
ROOT=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'));import task as runner
recipe=runner.verify(ROOT);sys.path.insert(0,recipe['cpu_upstream']);import torch
report=[]
for directory in sorted((ROOT/'runs').iterdir()):
 if not directory.is_dir():continue
 task=directory.name;checkpoint=directory/'checkpoint.pt'
 if not checkpoint.exists():
  assert not list(directory.iterdir()),task
  continue
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
 identity=dict(format=runner.protocol.FORMAT,recipe_sha256=runner.bo.digest(ROOT/'recipe.json'),task=task)
 assert saved['identity']==identity
 runner.protocol.check_accounting(recipe,saved['progress'],saved['rows'])
 assert saved['oracle_calls']==saved['progress']['fresh_evaluations']
 pending=directory/'pending.pt'
 assert not pending.exists(),task+' has pending event; do not replay'
 backup=OP/'checkpoints'/task;backup.mkdir(parents=True,exist_ok=True)
 shutil.copy2(checkpoint,backup/'checkpoint.pt')
 assert runner.bo.digest(checkpoint)==runner.bo.digest(backup/'checkpoint.pt')
 failed=ROOT/'dispatch'/(task+'.failed.json')
 if failed.exists():
  failure=json.loads(failed.read_text());log=(ROOT/'dispatch'/(task+'.log')).read_text()
  assert failure.get('exit_code')==0 or "KeyError: 'sequences'" in log or "KeyError: 'z'" in log,task
  failed.rename(OP/(task+'.previous_failure.json'))
 report.append(dict(task=task,sha256=runner.bo.digest(checkpoint),fresh=saved['progress']['fresh_evaluations'],pending=False,backup=str(backup/'checkpoint.pt')))
runner.bo.atomic_json(OP/'checkpoint_audit.json',dict(passed=True,at=time.time(),recipe_sha256=runner.bo.digest(ROOT/'recipe.json'),checkpoints=report))
print(json.dumps(dict(passed=True,checkpoints=len(report),fresh=sum(x['fresh'] for x in report))))
