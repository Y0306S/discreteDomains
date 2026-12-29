"""Release only audited known failures; retain all completed SQL and exact proposals."""
import pickle,sqlite3,sys
from pathlib import Path
OP=Path(__file__).resolve().parent;ROOT=OP.parents[1];sys.path.insert(0,str(ROOT))
from common import *


def main():
 for host in ['LLMOptimizer4','LLMOptimizer5']:
  expected={s['slot'] for s in load(OP/'allocation.json')['workers'] if s['host']==host}
  if set(load(OP/host/'memory_configuration/complete.json',{}).get('slots',[]))!=expected:raise RuntimeError('Wait for all databases to use the shared-memory fix: '+host)
 out=[]
 for journal_path in sorted((ROOT/'runs').glob('*/runtime.sqlite')):
  task=journal_path.parent.name;f=ROOT/'task_pauses'/(task+'.json')
  own=lock(ROOT/'runs'/task/'task.lock');p=journal_path
  try:
   log=ROOT/'logs'/(task+'.log');text=log.read_text()
   db=sqlite3.connect(str(p),timeout=30);repairs=[]
   try:
    for key,raw in db.execute("SELECT key,value FROM kv WHERE key LIKE 'measurement/%'").fetchall():
     value=pickle.loads(raw)
     if value['status'] in ['complete','safe_failed']:continue
     if not ('psycopg.errors.DiskFull: could not resize shared memory segment' in text and 'No space left on device' in text):
      raise RuntimeError('Unknown interrupted measurement requires separate audit: '+task+' '+key)
     evidence=dict(task=task,key=key,prior_record=value,terminal_exception='psycopg.errors.DiskFull',
      reason='Read-only statement aborted by PostgreSQL shared-memory allocation failure; task process has exited',
      log_sha256=sha(log),memory_fix='sysv',at=time.time())
     atomic(OP/'recovery'/task/(key.replace('/','_')+'.json'),evidence)
     value.update(status='safe_failed',audit=str(OP/'recovery'/task/(key.replace('/','_')+'.json')),
      failures=[dict(reason=evidence['terminal_exception'],at=time.time())])
     with db:db.execute('UPDATE kv SET value=? WHERE key=?',(pickle.dumps(value,protocol=4),key))
     repairs.append(key)
   finally:db.close()
   if f.exists():
    target=OP/'recovery'/task/'original_task_pause.json';target.parent.mkdir(parents=True,exist_ok=True);f.replace(target)
   out.append(dict(task=task,known_failed_measurements_marked_safe=repairs,completed_measurements_unchanged=True))
  finally:own.close()
 atomic(OP/'validation/recovery_audit.json',dict(tasks=out,at=time.time(),unknown_SQL_replayed=False))
 print('AUDITED RECOVERY READY',len(out),flush=True)

if __name__=='__main__':main()
