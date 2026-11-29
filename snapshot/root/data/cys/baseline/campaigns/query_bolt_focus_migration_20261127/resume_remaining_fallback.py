"""Explicitly resume audited tasks using nine existing idle database slots."""
import fcntl
import pickle
import sqlite3
import sys
from common import *
from prepare_random_fallback import measurements
from prepare_remaining_fallback import OUT,POLICY

def main():
    require_host('LLMOptimizer4')
    if (OUT/'resumed.json').exists():
        print(json.dumps(load(OUT/'resumed.json')));return
    staged=load(OUT/'staged.json');baseline=load(OUT/'baseline.json')
    assert staged['sql_calls']==0 and staged['policy_sha256']==sha(POLICY)
    assert baseline['recipe_sha256']==sha(BOLT/'recipe.json')
    assert baseline['runner_sha256']==sha(BOLT/'run_lolbo.py')
    assert not (BOLT/'PAUSE').exists()
    assert alive(load(ROOT/'processes/bolt_supervisor.json'))
    sys.path.insert(0,str(OPS));import fleet
    specs=load(ROOT/'placement.json')['workers'][:9]
    assert [s['slot'] for s in specs]==list(range(9))
    locks=[];records=[]
    for spec in specs:
        assert not (BOLT/'slot_pauses'/f'worker{spec["slot"]:02}.PAUSE').exists()
        p=ROOT/'processes'/f'sql{spec["slot"]:02}.json'
        assert not alive(load(p)),'Worker already active'
        state=load(fleet.statusfile('bolt',spec['slot']),{})
        assert state.get('status')=='idle',state
        handle=(BOLT/'services'/f'slot{spec["slot"]}.lock').open('a')
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(handle)
        fleet.database_check(spec);records.append(p)
    for task,data in baseline['tasks'].items():
        folder=BOLT/'runs'/task
        handle=(folder/'task.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(handle)
        assert (BOLT/'task_pauses'/f'{task}.json').exists()
        with sqlite3.connect((folder/'runtime.sqlite').as_uri()+'?mode=ro',uri=True) as db:
            assert measurements(db)==data['measurements']
            p=pickle.loads(db.execute('SELECT value FROM kv WHERE key=?',(f'proposal/{data["round"]}',)).fetchone()[0])
            assert p['status']=='complete' and len(p['result']['items'])==10
    atomic(OUT/'resume.intent.json',dict(tasks=list(baseline['tasks']),slots=list(range(9)),at=time.time()))
    for task in baseline['tasks']:
        (BOLT/'task_pauses'/f'{task}.json').rename(OUT/task/'pause.removed_on_resume.json')
    deferred=load(BOLT/'deferred_tasks.json',{})
    atomic(OUT/'original_deferred_tasks.json',deferred)
    deferred['tasks']=[t for t in deferred.get('tasks',[]) if t['task'] not in baseline['tasks']]
    deferred['resume_amendment']=str(POLICY)
    atomic(BOLT/'deferred_tasks.json',deferred)
    atomic(OUT/'resumed.json',dict(tasks=list(baseline['tasks']),slots=list(range(9)),
        policy_sha256=sha(POLICY),saved_evaluations=158489,target_evaluations=160000,at=time.time()))
    for handle in locks:handle.close()
    # Supervisors only launch absent records. Archive proven-dead identities
    # after releasing leases; existing locks still prevent duplicate execution.
    for p in records:p.rename(OUT/('previous_'+p.name))
    print(json.dumps(load(OUT/'resumed.json')),flush=True)

if __name__=='__main__':main()
