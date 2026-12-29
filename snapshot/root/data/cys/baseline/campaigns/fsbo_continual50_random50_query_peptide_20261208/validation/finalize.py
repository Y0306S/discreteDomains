from pathlib import Path
import sys,time,json
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,sha,atomic,verify_pins
cfg=verify_pins()
checks=[r/'validation/static.json',r/'validation/recovery_checks.json',r/'validation/inference_load.json',r/'validation/replica_encode.json']+[r/'validation'/(h+'.preflight.json') for h in cfg['hosts']]
for path in checks:assert read(path)['passed'],path
assert not list((r/'query/random_initialization').glob('*/oracle_unknown.json'))
assert not (r/'STOP').exists() and not (r/'PAUSE').exists()
for h in cfg['hosts']:
 d=read(r/'validation'/(h+'.preflight.json'));assert d['quota_cores']==cfg['hosts'][h]['quota']
assert read(r/'validation/inference_load.json')['tasks']==20
atomic(r/'READY.json',dict(passed=True,config_sha256=sha(r/'config.json'),checks={str(p):sha(p) for p in checks},at=time.time(),
 limitations='New preflight and inference validation; inherited unchanged source-only trainer checks; full production and 100000-step handoffs not yet executed.'))
print(json.dumps(dict(passed=True,checks=len(checks),config_sha256=sha(r/'config.json'))))
