"""Recover an explicitly returned DiskFull error without reexecuting its SQL."""
from pathlib import Path
import shutil,sys,time,json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'code'))
from common import read,load,save,sha,atomic,ticks,lock,verify_pins

def main():
 cfg=verify_pins();task='CEB_8A161';d=R/'query/group3/runs'/task
 op=R/'operations/CEB_8A161_DiskFull_20261214';op.mkdir(exist_ok=True)
 recipepath=R/'query/group3/recipe.json';recipe=read(recipepath)
 from query_fsbo_eval import peptide_turbo
 peptide_turbo(recipe)
 with lock(R/'locks'/('query_'+task+'.lock')):
  assert not (d/'complete.json').exists() and (d/'failed.json').exists()
  process=read(d/'process.json');assert process['host']=='Controller' and ticks(process['pid'])!=str(process['start_ticks'])
  assert not (R/'query/group3/claims'/task).exists()
  u=read(d/'oracle_unknown.json');pending=load(d/'pending.pkl');state=load(d/'state.pkl')
  assert u['identity']==pending['identity']==state['identity']
  assert u['identity']['recipe_sha256']==sha(recipepath)
  assert u['event']==pending['event']==state['rounds']+1==69 and u['item']==3
  assert pending['candidates'][u['item']]==u['candidate']
  trace=(d/'worker.log').read_text().rsplit('Traceback (most recent call last):',1)[1]
  message='could not write to file "pg_tblspc/32776/PG_16_202307071/pgsql_tmp/pgsql_tmp33194.3.fileset/i5527of8192.p0.0": No space left on device'
  assert 'psycopg.errors.DiskFull: '+message in trace
  pglog=Path('/dev/shm/fsbo_continual50_20261208/Controller/w00/campaign.log')
  log=pglog.read_text();assert '2026-12-14 02:18:03.010 CST [33196] ERROR:' in log
  assert 'pgsql_tmp33194.3.fileset/i5657of8192.p1.0": No space left on device' in log
  receipt=d/'event69.item3.pkl';assert not receipt.exists()
  for name in ['worker.log','failed.json','oracle_unknown.json','pending.pkl','state.pkl','process.json']:
   assert not (op/name).exists();shutil.copy2(d/name,op/name)
  (op/'postgres_failure_excerpt.txt').write_text(log[log.index('2026-12-14 02:18:03.010 CST [33196] ERROR:'):])
  completed={str(p.relative_to(R)):sha(p) for p in (R/'query/group3/runs').glob('*/complete.json')};assert len(completed)==49
  atomic(op/'completed_before.json',completed)
  warm=read(R/'query/random_initialization'/task/'complete.json')
  penalty=min(max(x['runtime'] for x in warm['rows']),100.)
  result=dict(runtime=penalty,censored=1,status='query_resource_error',sqlstate='53100',error=message,
    resource_limit='tmpfs_capacity',failed_measurement_not_retried=True,recovery_audit=str(op/'audit.json'))
  row=dict(u['candidate'],score=-float(penalty),runtime=float(penalty),censored=True,feasible=False,
   measurement=result,cached=False,phase='acquisition')
  save(receipt,row)
  audit=dict(task=task,event=69,item=3,receipt=str(receipt),receipt_sha256=sha(receipt),
   classification='Explicit PostgreSQL DiskFull with traceback and matching backend temp-file evidence; retain as censored resource error; no SQL retry',
   penalty_seconds=penalty,penalty_is_not_measured_runtime=True,at=time.time(),
   state_sha256=sha(d/'state.pkl'),pending_sha256=sha(d/'pending.pkl'),completed_receipts_unchanged=True)
  atomic(op/'audit.json',audit)
  assert audit['state_sha256']==sha(op/'state.pkl') and audit['pending_sha256']==sha(op/'pending.pkl')
  for path,digest in completed.items():assert sha(R/path)==digest
  (d/'failed.json').rename(op/'released_failed.json')
  print(json.dumps(audit))
if __name__=='__main__':main()
