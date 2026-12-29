#!/usr/bin/env python3
import hashlib,json,pathlib,pickle,sqlite3,time,shutil
R=pathlib.Path('/root/data/cys/baseline/campaigns/bolt_online_cumulative50_qwen35_20261222/cohort2/query/evaluation')
OUT=R/'operations'/'recovery_20261224_diskfull'; BEFORE=OUT/'before';BEFORE.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
failed=sorted((R/'runs').glob('*/failed.json')); report=[]
for marker in failed:
 task=marker.parent.name; log=marker.parent/'worker.log'; journal=marker.parent/'runtime.sqlite'; text=log.read_text(errors='replace')
 matches=[line for line in text.splitlines() if 'psycopg.errors.DiskFull:' in line and 'No space left on device' in line]
 if not matches:raise RuntimeError(f'{task}: not an explicit DiskFull terminal SQL error')
 db=sqlite3.connect(journal);rows=db.execute('select key,value from kv').fetchall();measurement=[(k,pickle.loads(v)) for k,v in rows if k.startswith('measurement/')];started=[(k,v) for k,v in measurement if v.get('status')=='started']
 if len(started)!=1:raise RuntimeError(f'{task}: expected exactly one unresolved measurement, got {len(started)}')
 key,entry=started[0]
 if entry.get('result') is not None:raise RuntimeError(f'{task}: unresolved entry contains result')
 backup=BEFORE/f'{task}.sqlite';bc=sqlite3.connect(backup);db.backup(bc);bc.close()
 shutil.copy2(marker,BEFORE/f'{task}.failed.json');shutil.copy2(log,BEFORE/f'{task}.worker.log')
 failure=dict(kind='postgres_temporary_storage_exhausted',sqlstate='53100',error=matches[-1],at=time.time(),terminal_statement_error=True,provenance=str(BEFORE/f'{task}.worker.log'))
 updated=dict(status='safe_failed',argument=entry['argument'],failures=[failure],at=time.time(),recovery_audit='explicit PostgreSQL DiskFull; no successful SQL result was returned')
 db.execute('update kv set value=? where key=?',(pickle.dumps(updated,protocol=4),key));db.commit();db.close()
 # Remove the dispatcher hold only after the durable journal rewrite and evidence copy.
 marker.unlink()
 report.append(dict(task=task,key=key,previous_status='started',new_status='safe_failed',error=failure['error'],backup_sha256=sha(backup),log_sha256=sha(BEFORE/f'{task}.worker.log'),removed_hold=True))
summary=dict(at=time.time(),tasks=report,policy='Replay only the exact measurement with explicit PostgreSQL SQLSTATE 53100 DiskFull evidence; the configured evaluator now maps repeat temporary/shared-memory exhaustion to the existing censored 100-second resource penalty. Unknown connection outcomes remain unresolved.')
(OUT/'audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
