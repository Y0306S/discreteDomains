"""Finite warm20 generation supervisor; releases only its six GPUs on completion."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'recipe.json').read_text())
sys.path.insert(0,CFG['source_code'])
from query_protocol import atomic
INFERENCE_PYTHON='/root/data/cys/baseline/envs/taskset_qwen35_fast_20261030/bin/python'
GENERATION_PYTHON='/root/data/cys/envs/bolt_clean_venv/bin/python'


def ticks(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return fields[19] if fields[0]!='Z' else None
    except (FileNotFoundError, ProcessLookupError):
        return None


def live(record):
    return ticks(record['pid'])==record['start_ticks']


def start(command,name,**extra):
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    env.pop('ML_QWEN_POOL_CONFIG',None)
    with (ROOT/'logs'/f'{name}.log').open('ab',buffering=0) as log:
        p=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True,env=env,cwd=str(ROOT))
    d=dict(pid=p.pid,start_ticks=ticks(p.pid),command=command,at=time.time(),**extra)
    atomic(ROOT/'services'/f'{name}.process.json',d)
    return p,d


def stop_owned(record):
    if live(record):
        os.kill(record['pid'],signal.SIGTERM)


def main():
    with (ROOT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        restarts={i:0 for i in range(6)}
        children=[]
        for attempt in range(3):
            if (ROOT/'PAUSE').exists():
                return
            child,record=start([GENERATION_PYTHON,str(ROOT/'generate.py')],'generation',attempt=attempt)
            children.append(child)
            while child.poll() is None:
                for i in range(6):
                    receipt=ROOT/'services'/f'replica{i}.process.json'
                    d=json.loads(receipt.read_text())
                    if not live(d):
                        if restarts[i]>=2:
                            atomic(ROOT/'PAUSE',dict(reason='Replica restart limit',replica=i,at=time.time()))
                            atomic(ROOT/'supervisor_status.json',dict(stage='needs_attention',reason='Replica restart limit',replica=i,at=time.time()))
                            return
                        restarts[i]+=1
                        p,_=start([INFERENCE_PYTHON,str(Path(CFG['source_code'])/'qwen_inference_server.py'),
                            'replica','--config',str(ROOT/'services'/f'replica{i}.json')],f'replica{i}',gpu=i//3,restarts=restarts[i])
                        children.append(p)
                atomic(ROOT/'supervisor_status.json',dict(stage='generation_active',attempt=attempt,
                    generation_pid=child.pid,restarts=restarts,at=time.time()))
                time.sleep(15)
            if (ROOT/'COMPLETED.json').exists():
                # Coordinator performed a full final validation and wrote this
                # marker only after all4000 accepted plans were durably saved.
                for i in range(6):
                    stop_owned(json.loads((ROOT/'services'/f'replica{i}.process.json').read_text()))
                deadline=time.time()+45
                while time.time()<deadline:
                    records=[json.loads((ROOT/'services'/f'replica{i}.process.json').read_text()) for i in range(6)]
                    if not any(live(d) for d in records):
                        break
                    time.sleep(1)
                if any(live(d) for d in records):
                    atomic(ROOT/'supervisor_status.json',dict(stage='complete_service_shutdown_pending',at=time.time()))
                    return
                atomic(ROOT/'READY_FOR_CPU_SWITCH.json',dict(generation_complete=True,
                    accepted_plans=4000,tasks=200,sql_evaluations=0,owned_gpu_instances_stopped=True,at=time.time()))
                atomic(ROOT/'supervisor_status.json',dict(stage='complete_ready_for_cpu_switch',at=time.time()))
                return
            if (ROOT/'PAUSE').exists():
                return
        atomic(ROOT/'supervisor_status.json',dict(stage='needs_attention',reason='Generation retry limit',at=time.time()))


if __name__=='__main__':
    main()
