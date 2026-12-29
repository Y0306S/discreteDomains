"""Checkpoint inference-only workers under a SQLite write barrier; preserve broker jobs.

Never use this on an unknown SQL outcome. No journal records are rewritten.
The old supervisors must still see STOP, preventing readmission or failure markers.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def load(p):return json.loads(p.read_text())
def encoded(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def main():
    assert (ROOT/'STOP').exists()
    broker=load(ROOT/'query/services/broker.json')['journal']
    events=[]
    for task in load(ROOT/'recipe.json')['query']['test']:
        with (ROOT/'locks'/(task+'.claim')).open('a') as claim:
            try:fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:continue
        folder=ROOT/'query/runs'/task
        with sqlite3.connect(folder/'observations.sqlite',timeout=15) as db:
            # No evaluator can commit pending=in_flight while this barrier is held.
            # Production measure_pending commits that state BEFORE starting SQL.
            db.execute('BEGIN IMMEDIATE')
            state=dict(db.execute('SELECT key,value FROM state'))
            assert json.loads(state.get('pending','null')) is None, task
            count=db.execute('SELECT count(*) FROM records').fetchone()[0]
            build=json.loads(state.get(f'batch_build_{count}','{}'))
            attempt=build.get('attempts',0)
            request=json.loads(state[f'batch_request_{count}_{attempt}'])
            assert 'response' not in request, task
            rng=json.loads(state['inference_rng'])
            with sqlite3.connect(f'file:{broker}?mode=ro',uri=True,timeout=15) as journal:
                candidates=journal.execute(
                    "SELECT id,body,response,error FROM requests WHERE json_extract(body,'$.task')=? "
                    "AND json_extract(body,'$.rng.counter')=?",
                    (str(folder),rng['counter'])).fetchall()
            assert len(candidates)==1,(task,len(candidates))
            request_id,raw,response,error=candidates[0];body=json.loads(raw)
            assert error is None,(task,error)
            assert body['rng']==rng and body['messages']==request['messages']
            assert body['settings']==request['settings'] and body['run_id']==ROOT.name
            assert hashlib.sha256(encoded({k:v for k,v in body.items() if k!='request_id'})).hexdigest()==request_id
            execution=load(folder/'execution.json')
            pid=execution['pid'];ticks=execution['start_ticks'];host=execution['host']
            assert host in ('LLMOptimizer4','LLMOptimizer5')
            script=("from pathlib import Path; import os,signal,json; "
                f"pid={pid!r}; proc=Path('/proc')/str(pid); "
                "actual=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]; "
                f"assert actual=={ticks!r}; cmd=proc.joinpath('cmdline').read_bytes(); "
                f"assert {str(ROOT).encode()!r} in cmd and {task.encode()!r} in cmd; "
                "os.kill(pid,signal.SIGKILL); print(json.dumps(dict(pid=pid,identity_checked=True)))")
            result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,
                shlex.join(['/usr/bin/python3','-c',script])],capture_output=True,text=True,timeout=30,check=True)
            event=dict(task=task,host=host,pid=pid,start_ticks=ticks,records=count,
                pending_sql=None,sqlite_write_barrier_held=True,request_id=request_id,
                broker_response_already_saved=response is not None,
                broker_request_cancelled=False,request_messages_changed=False,
                rng_counter=rng['counter'],worker=json.loads(result.stdout),at=time.time())
            events.append(event)
            # Release the barrier only after the identity-checked process was stopped.
            db.rollback()
            (HERE/'inference_quiescence.json').write_text(json.dumps(dict(events=events),indent=2)+'\n')
    print(json.dumps(dict(stopped_inference_only_workers=len(events),tasks=[e['task'] for e in events])))


if __name__=='__main__':main()
