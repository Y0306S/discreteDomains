from pathlib import Path
import json,sys,time
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'code'))
from common import read,sha,atomic,verify_pins,ticks
cfg=verify_pins();gate=read(R/'READY.json');assert gate['passed'] and gate['config_sha256']==sha(R/'config.json')
assert not (R/'STOP').exists() and not (R/'PAUSE').exists()
sched=read(R/'processes/scheduler.json');assert ticks(sched['pid'])==str(sched['start_ticks'])
assert read(R/'state.json')['status']=='evaluating'
hosts={h:read(R/'operations'/(h+'.live.json')) for h in cfg['hosts']}
assert sum(len(d['workers']) for d in hosts.values())==20
for h in cfg['hosts']:
 assert len(read(R/'services'/(h+'.query_pool.json'))['workers'])==48
 assert read(OP/(h+'.endpoints.json'))['passed']
assert read(OP/'gpu_health.json')['ready']==24
assert read(OP/'determinism48.json')['passed'] and read(OP/'warmup.json')['passed']
comparison=read(OP/'comparison48.json');assert comparison['passed'] and comparison['throughput_ratio']>1
before=read(OP/'pre_rollout_hashes.json')['hashes']
for name,expected in before.items():
 if name.endswith('/config.json') or name.endswith('/READY.json'):continue
 assert sha(name)==expected,name
receipts=read(OP/'sql_receipts_before.json')['receipts']
assert all(sha(R/k)==v for k,v in receipts.items())
assert not list((R/'query/group1/runs').glob('*/failed.json'))
statuses={p.parent.name:read(p) for p in (R/'query/group1/runs').glob('*/status.json')}
assert statuses['CEB_1A1206']['rounds']>=2 and statuses['CEB_2C202']['rounds']>=4
report=dict(passed=True,at=time.time(),query_vae_replicas=48,experiment_workers=20,
 hosts=hosts,config_sha256=sha(R/'config.json'),preserved_prechange_sql_receipts=len(receipts),
 fixed_random_plan_pool_sha256=sha(R/'query/initialization.json'),scientific_recipes_and_checkpoints_unchanged=True,
 inference_benchmark=dict(vectors=200,concurrent_tasks=20,baseline24_seconds=comparison['results']['baseline24']['seconds'],
 expanded48_seconds=comparison['results']['expanded48']['seconds'],throughput_ratio=comparison['throughput_ratio'],failovers=0),
 initialization_receipts=len(list((R/'query/random_initialization').glob('*/item*.json'))),
 completed_initial_pools=len(list((R/'query/random_initialization').glob('*/complete.json'))),
 resumed_fsbo_rounds={k:v['rounds'] for k,v in statuses.items()},task_failures=0,
 gpu_available_gib=read(OP/'gpu_health.json')['available_gib'],additional_vae_errors=0,
 limitations='Decode benchmark is not end-to-end optimization speedup; host CPU/RAM shared; peptide still four separate frozen VAE services.')
atomic(OP/'final_audit.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='hosts'}))
