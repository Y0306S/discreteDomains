"""Release a proven pre-SQL connection failure, retaining all measurements."""
from pathlib import Path
import json, shutil, subprocess, sys, time, shlex

R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'code'))
from common import read,sha,atomic,lock,verify_pins

task='CEB_11A44'
run=R/'query/group4/runs'/task
init=R/'query/random_initialization'/task
op=R/'operations/CEB_11A44_connection_20261215'
with lock(R/'locks'/('query_'+task+'.lock')):
    cfg=verify_pins()
    assert not op.exists(), 'Recovery already attempted; inspect its receipt'
    assert not (R/'STOP').exists() and not (R/'PAUSE').exists()
    process=read(run/'process.json')
    assert process['host']=='LLMOptimizer3'
    assert not (R/'query/group4/claims'/task).exists()
    assert not (run/'state.pkl').exists()
    trace=(run/'worker.log').read_text()
    assert trace.count('Traceback (most recent call last):')==1
    assert trace.rstrip().endswith('psycopg.errors.ConnectionTimeout: connection timeout expired')
    assert 'conn = psycopg.connect(' in trace
    assert 'result=oracle(candidate[\'plan\'],timeout)' in trace
    marker=read(init/'oracle_unknown.json')
    pool=read(R/'query/initialization.json')[task]
    assert marker['index']==3 and marker['plan']==pool['plans'][3]['plan']
    assert marker['identity']['pool_sha256']==sha(R/'query/initialization.json')
    assert marker['identity']['statement_timeout_seconds']==50
    assert len(list(init.glob('item*.json')))==3
    for i in range(3):
        row=read(init/('item%02d.json'%i))
        assert row['identity']==marker['identity'] and row['plan']==pool['plans'][i]['plan']
    assert not (init/'item03.json').exists()
    code="""import json,sys
from pathlib import Path
import psycopg
p=Path('/proc/%d/stat')
assert not p.exists(), 'Old worker PID exists; inspect ownership'
with psycopg.connect(host='127.0.0.1',port=24801,dbname='imdb',user='imdb',password='imdb',connect_timeout=8,autocommit=True) as db:
 rows=db.execute(\"SELECT pid,state,query FROM pg_stat_activity WHERE datname='imdb' AND pid<>pg_backend_pid() AND state='active'\").fetchall()
 assert not rows, rows
 print(json.dumps(dict(old_worker_absent=True,active_sql=rows,select1=db.execute('SELECT 1').fetchone()[0])))
"""%process['pid']
    probe=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',process['host'],
        shlex.join(['/root/data/cys/envs/bolt_clean_venv/bin/python','-c',code])],capture_output=True,text=True,timeout=40)
    assert probe.returncode==0,probe.stderr+probe.stdout
    completed={str(p.relative_to(R)):sha(p) for p in (R/'query/group4/runs').glob('*/complete.json')}
    assert len(completed)==49
    op.mkdir(parents=True)
    for directory,label in [(run,'run'),(init,'initialization')]:
        shutil.copytree(directory,op/label)
    preserved={str(p.relative_to(R)):sha(p) for p in init.glob('item*.json')}
    atomic(op/'audit.json',dict(at=time.time(),task=task,status='proven_not_executed',
        failed_initialization_index=3,reason='psycopg.connect raised ConnectionTimeout before any connection returned or query execution',
        score_recorded=False,budget_slot_consumed=False,next_action='execute the same fixed plan for its first SQL measurement',
        probe=json.loads(probe.stdout),preserved_measurements=preserved,completed_task_receipts=completed))
    # Marker is an intent record, not an outcome; the archived traceback proves
    # this particular intent never reached SQL. Do not invent a runtime/penalty.
    (init/'oracle_unknown.json').unlink()
    (run/'failed.json').unlink()
    for path,digest in dict(completed,**preserved).items():assert sha(R/path)==digest
    atomic(op/'released.json',dict(at=time.time(),task=task,requeued=True,prior_measurements_unchanged=True))
    print(json.dumps(read(op/'released.json')))
