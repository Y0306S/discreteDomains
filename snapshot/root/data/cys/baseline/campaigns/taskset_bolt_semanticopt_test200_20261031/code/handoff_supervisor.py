"""One-shot global BOLT-generation -> SemanticOPT GPU handoff."""
import json
import os
from pathlib import Path
import subprocess
import time
from campaign_io import canonical, sha
from qwen_inference_transport import http_json

ROOT=Path(__file__).resolve().parents[1]


def record(**values):
    (ROOT/'services/handoff.json').write_text(canonical(dict(at=time.time(),**values)))
    print(canonical(values),flush=True)


def main():
    import fcntl
    lock=(ROOT/'services/handoff.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pid=int((ROOT/'services/bolt_generator.pid').read_text())
    record(status='waiting_for_2000_starts',generator_pid=pid)
    while True:
        try:
            os.kill(pid,0)
            stat=Path(f'/proc/{pid}/stat').read_text().split()[2]
            if stat=='Z': break
        except (ProcessLookupError,FileNotFoundError):
            break
        time.sleep(15)
    completion=ROOT/'starts/COMPLETE.json'
    if not completion.exists():
        record(status='blocked',reason='Generator exited before committing all 2000 starts; inspect its log')
        return
    done=json.loads(completion.read_text())
    manifest=ROOT/'starts/manifest.json'
    data=json.loads(manifest.read_text())
    tasks={t['task_id'] for t in json.loads((ROOT/'assets/tasks.json').read_text())}
    if done['sha256']!=sha(manifest) or set(data['tasks'])!=tasks or any(len(v)!=10 for v in data['tasks'].values()):
        raise RuntimeError('Global BOLT start manifest failed verification')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_QWEN_DEVICE_MAP='cuda:0',
        ML_QWEN_POOL_CONFIG='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        PYTHONPATH='/root/data/cys/baseline/artifacts/taskset_llm_fsbo_test200_20261031/inference_deps')
    settings=json.loads((ROOT/'settings.json').read_text())
    with (ROOT/'logs/semantic0.log').open('a') as log:
        process=subprocess.Popen([settings['inference_python'],'-u',str(ROOT/'code/qwen_inference_server.py'),
            'replica','--config',str(ROOT/'services/semantic0.json')],env=env,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True)
    (ROOT/'services/semantic0.pid').write_text(str(process.pid))
    record(status='loading_semantic_replica',pid=process.pid,starts=2000)
    deadline=time.time()+1800
    while time.time()<deadline:
        if process.poll() is not None:
            raise RuntimeError('Handoff SemanticOPT replica exited; inspect semantic0.log')
        try:
            if http_json('http://127.0.0.1:19010/health',timeout=3).get('ready'):
                response=http_json('http://127.0.0.1:19020/add_replica',{'url':'http://127.0.0.1:19010'},timeout=20)
                record(status='complete',starts=2000,replica_pid=process.pid,broker=response)
                return
        except Exception:
            pass
        time.sleep(15)
    raise RuntimeError('Handoff model load exceeded 30 minutes')


if __name__=='__main__':
    main()
