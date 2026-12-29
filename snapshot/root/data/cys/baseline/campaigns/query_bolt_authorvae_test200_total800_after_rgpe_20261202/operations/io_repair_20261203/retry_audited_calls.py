"""Reclassify only proven terminal failures, then retry exact proposals on RAM DB."""
from pathlib import Path
import sys,json,sqlite3,pickle,time,os,shutil
N=Path(__file__).resolve().parent;R=N.parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'code'))
from common import *
import run_lolbo
from single_method import Journal
from backends import oracle
report=load(N/'short_read_outcome_audit.json');assert report['passed']
spec=load(N/'replacement_spec.json');os.environ.update(environment(spec))
with lock(N/'retry_audit.lock'):
    results=[]
    for e in report['evaluations']:
        task=e['task'];folder=R/'runs'/task
        with lock(folder/'task.lock'):
            path=folder/'runtime.sqlite'
            with sqlite3.connect(path) as db:
                backup=N/(task+'.before_retry.sqlite')
                if not backup.exists():
                    with sqlite3.connect(backup) as target:db.backup(target)
                identity=pickle.loads(db.execute("SELECT value FROM kv WHERE key='identity'").fetchone()[0])
            journal=Journal(path,identity)
            try:
                old=journal.get(e['key'])
                if old['status']=='started':
                    assert old==e['original_record']
                    journal.put(e['key'],dict(old,status='safe_failed',outcome_audit=str(N/'short_read_outcome_audit.json'),outcome_audited_at=time.time(),failures=[dict(kind='terminal_relation_short_read',error=x['error']) for x in e['terminal_errors']]))
                evaluate=oracle(task,50)
                result=journal.once(e['key'],old['argument'],lambda:evaluate(old['argument']['plan']),measurement=True)
                results.append(dict(task=task,key=e['key'],result=result));print(json.dumps(results[-1]),flush=True)
                atomic(N/'audited_retries.json',dict(results=results,storage='RAM tmpfs',database_spec=spec,at=time.time()))
            finally:journal.close()
    atomic(N/'audited_retries_passed.json',dict(passed=True,results=results,at=time.time()))
