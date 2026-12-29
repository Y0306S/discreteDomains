import json,sys,time,os
from pathlib import Path
R=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221');sys.path.insert(0,str(R/'code'))
from runtime import alive
host=sys.argv[1];s=json.loads((R/'dispatch'/(host+'.status.json')).read_text());wanted=set(json.loads((R/'operations/numerical_recovery_20261221/remaining_manifest.json').read_text())['tasks']);records=[]
for rec in s['live']:
 if rec['task'] not in wanted:continue
 valid=alive(rec);cmd=Path('/proc',str(rec['pid']),'cmdline').read_bytes().replace(b'\x00',b' ').decode() if valid else ''
 children=Path('/proc',str(rec['pid']),'task',str(rec['pid']),'children').read_text().split() if valid else []
 workers=[]
 for pid in children:
  try:
   wc=Path('/proc',pid,'cmdline').read_bytes().replace(b'\x00',b' ').decode()
   if 'recovery_worker.py' in wc:workers.append(int(pid))
  except FileNotFoundError:pass
 records.append(dict(task=rec['task'],pid=rec['pid'],alive=valid,recovery_launch='recovery_launch.py' in cmd,recovery_workers=workers,cpus=rec['cpus']))
out=dict(host=host,at=time.time(),live=len(records),recovery_launches=sum(v['recovery_launch'] for v in records),recovery_model_workers=sum(bool(v['recovery_workers']) for v in records),allocated_cores=len({cpu for rec in records for cpu in rec['cpus']}),admission=s['admission'],failures=s['failures'],records=records)
(R/'operations/numerical_recovery_20261221'/('remaining_verify_'+host+'.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
