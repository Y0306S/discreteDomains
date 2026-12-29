from pathlib import Path
import sys,tempfile,json
from unittest.mock import patch
r=Path(__file__).resolve().parents[2];sys.path.insert(0,str(r/'code'))
import scheduler
from common import atomic,read
checks={}
with tempfile.TemporaryDirectory() as td:
 root=Path(td);tasks=['task%d'%i for i in range(50)];cfg=dict(domains=dict(query=dict(groups=[tasks],vae_sha256='vae')))
 group=root/'query/group1';group.mkdir(parents=True);atomic(group/'recipe.json',{})
 with patch.object(scheduler,'ROOT',root):
  atomic(group/'runs/task49/failed.json',{'error':'injected'})
  assert scheduler.validate_group(cfg,'query',1) is None
  b=read(group/'barrier.json');assert b['failed_tasks']==['task49'] and len(b['incomplete_tasks'])==49
  assert b['admission_continues'] and not b['training_promotion_allowed']
  checks['late_failure_visible_healthy_admission_continues']=True
  for task in tasks[:-1]:atomic(group/'runs'/task/'complete.json',{})
  assert scheduler.validate_group(cfg,'query',1) is None
  b=read(group/'barrier.json');assert b['status']=='waiting_for_task_recovery' and len(b['completed_tasks'])==49
  assert not (group/'validated.json').exists()
  checks['failed_task_blocks_only_cohort_promotion']=True
  # A malformed completed receipt must still fail scientific validation.
  (group/'runs/task49/failed.json').unlink();atomic(group/'runs/task49/complete.json',{})
  try:scheduler.validate_group(cfg,'query',1)
  except KeyError:pass
  else:raise AssertionError('invalid completion promoted')
  checks['completion_integrity_checks_preserved']=True
atomic(r/'operations/failure_isolation_20261209/tests.json',dict(passed=True,checks=checks))
print(json.dumps(checks))
