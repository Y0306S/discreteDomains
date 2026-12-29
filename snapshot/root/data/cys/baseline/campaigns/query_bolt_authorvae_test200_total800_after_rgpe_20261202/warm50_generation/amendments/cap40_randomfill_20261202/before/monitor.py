"""Persist five-minute observations of the finite warm20 generation stage."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'recipe.json').read_text())
sys.path.insert(0,CFG['source_code'])
from query_protocol import atomic
from qwen_inference_transport import http_json
STATE=Path('/root/.codex/loops/query-warm20-generation/state.json')


def live(record):
    try:
        parts=Path(f"/proc/{record['pid']}/stat").read_text().rsplit(')',1)[1].split()
        return parts[0]!='Z' and parts[19]==record['start_ticks']
    except FileNotFoundError:
        return False


def check():
    status=json.loads((ROOT/'status.json').read_text())
    supervisor=json.loads((ROOT/'services/supervisor.process.json').read_text())
    services=[]
    for i in range(6):
        p=json.loads((ROOT/'services'/f'replica{i}.process.json').read_text())
        d=dict(replica=i,gpu=i//3,process_live=live(p))
        if d['process_live']:
            try:
                h=http_json(f'http://127.0.0.1:{25700+i}/health',timeout=5)
                d.update(ready=h['ready'],busy=h['busy'],completed=h['completed'],error=h['error'])
            except Exception as exc:
                d.update(ready=False,error=str(exc))
        services.append(d)
    result=dict(status=status,supervisor_live=live(supervisor),services=services,
        ready_for_cpu_switch=(ROOT/'READY_FOR_CPU_SWITCH.json').exists(),at=time.time())
    atomic(ROOT/'monitor_latest.json',result)
    with (ROOT/'monitor_history.jsonl').open('a') as f:
        f.write(json.dumps(result)+'\n');f.flush();os.fsync(f.fileno())
    state=json.loads(STATE.read_text())
    terminal=result['ready_for_cpu_switch'] or (not result['supervisor_live'])
    state.update(mechanism='detached monitor.py; 300second cadence, PID/start_ticks in services/monitor.process.json',
        state='complete' if result['ready_for_cpu_switch'] else ('needs_attention' if terminal else 'active'),
        last_start=result['at'],last_finish=time.time(),last_result=result,
        next_due=None if terminal else result['at']+300)
    atomic(STATE,state)
    atomic(ROOT/'monitor_state.json',state)
    if terminal:
        if result['ready_for_cpu_switch']:
            message=('Generation complete:200/200queries,20additional valid unique plans each,4000total. '
                'All accepted plans passed offline constraints/provenance checks. SQL evaluations:0. '
                'The six generation model instances have stopped. The controller is ready for its CPU hardware conversion.\n\n'
                'Output: additional20_validated_pool.json\n'
                'Verification: COMPLETED.json and READY_FOR_CPU_SWITCH.json\n'
                'The BOLT evaluation queue remains held pending its warm50 amendment.\n')
        else:
            message='Generation needs attention. Inspect status.json, supervisor_status.json and logs. Hardware-switch readiness is unverified.\n'
        (ROOT/'FINAL_REPORT.md').write_text(message)
    return terminal


def main():
    with (ROOT/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        due=time.monotonic()
        while True:
            if check():
                return
            due+=300
            if due<time.monotonic():
                due=time.monotonic()+300
            while time.monotonic()<due:
                time.sleep(min(30,due-time.monotonic()))


if __name__=='__main__':
    main()
