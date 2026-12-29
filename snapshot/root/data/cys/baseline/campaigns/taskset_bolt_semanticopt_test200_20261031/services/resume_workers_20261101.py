"""Restart the existing host allocations after explicit inference-only recovery."""
from pathlib import Path
import argparse,fcntl,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from campaign_io import verify_campaign,require_live_gates
p=argparse.ArgumentParser();p.add_argument('--host',required=True,choices=['LLMOptimizer2','LLMOptimizer4']);args=p.parse_args()
lock=(ROOT/f'services/resume_workers_20261101.{args.host}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
verify_campaign(ROOT);require_live_gates(ROOT)
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  av=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
  if av and 'python' in Path(av[0]).name and '-c' not in av and any(Path(x).name in ['run_campaign_worker.py','released_cpu_worker.py'] for x in av):raise RuntimeError('Existing campaign worker alive: '+proc.name)
 except (FileNotFoundError,PermissionError):pass
settings=json.loads((ROOT/'settings.json').read_text());env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
rows=[]
for index in range(settings['cpu_pools'][args.host]['max_new_workers']):
 command=[settings['worker_python'],'-u',str(ROOT/'code/run_campaign_worker.py'),'--host',args.host,'--index',str(index)]
 with (ROOT/f'logs/worker.{args.host}.{index}.resume_20261101.log').open('a') as log:
  process=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 rows.append(dict(index=index,pid=process.pid,command=command,at=time.time()))
extras=json.loads((ROOT/f'services/released_cpu_handoff.{args.host}.json').read_text())['workers']
for old in extras:
 command=[settings['worker_python'],'-u',str(ROOT/'services/released_cpu_worker.py'),'--host',args.host,'--extra-index',str(old['extra_index']),'--cpu',str(old['cpu'])]
 with (ROOT/f'logs/worker.{args.host}.{old["index"]}.resume_20261101.log').open('a') as log:
  process=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 rows.append(dict(index=old['index'],pid=process.pid,command=command,at=time.time(),cpu=old['cpu']))
record={'host':args.host,'workers':len(rows),'at':time.time(),'processes':rows}
(ROOT/f'services/resume_20261101.{args.host}.json').write_text(json.dumps(record,indent=2));print(json.dumps({'host':args.host,'workers':len(rows),'pids':[r['pid'] for r in rows]}))
