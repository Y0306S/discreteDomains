from pathlib import Path
import json,sys,time
from collections import Counter
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,sha,atomic,ticks
cfg=read(r/'config.json');ready=read(r/'READY.json');assert ready['passed'] and ready['config_sha256']==sha(r/'config.json')
sched=read(r/'processes/scheduler.json');assert ticks(sched['pid'])==str(sched['start_ticks'])
hosts={h:read(r/'operations'/(h+'.live.json')) for h in cfg['hosts']}
assert sum(len(h['workers']) for h in hosts.values())==20
assert sum(h['assigned_optimizer_cores'] for h in hosts.values())==182
rows=[read(p) for p in (r/'query/random_initialization').glob('*/item*.json')]
failures=list((r/'query/group1/runs').glob('*/failed.json'));assert not failures
snapshot=dict(at=time.time(),state=read(r/'state.json'),hosts=hosts,scheduler=sched,workers=20,
 aggregate_quota_cores=188,assigned_optimizer_cores=182,support_cores=6,
 initialization_sql_receipts=len(rows),initialization_outcomes=dict(Counter(x['measurement']['status'] for x in rows)),
 initialized_tasks=len(list((r/'query/random_initialization').glob('*/complete.json'))),
 completed_tasks=len(list((r/'query/group1/runs').glob('*/complete.json'))),task_failures=0,
 active_initialization_sql_markers=len(list((r/'query/random_initialization').glob('*/oracle_unknown.json'))),
 config_sha256=sha(r/'config.json'),fixed_random_plan_pool_sha256=sha(r/'query/initialization.json'),
 notes='Initial SQL markers may be live inflight; do not replay them. Assigned cores are capacity, not continuous busy cores. All four hosts audited PID/start ticks/affinity. Detached finite queues; no recurring monitor installed.')
atomic(r/'operations/launch_snapshot.json',snapshot)
print(json.dumps({k:v for k,v in snapshot.items() if k not in ['hosts','scheduler','state']}))
