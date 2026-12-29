"""Launch the authorized host pool once; workers enforce validation gates."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from campaign_io import require_live_gates,verify_campaign

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True,choices=['LLMOptimizer2','LLMOptimizer4']);args=p.parse_args()
    settings=json.loads((ROOT/'settings.json').read_text());verify_campaign(ROOT);require_live_gates(ROOT)
    lock=(ROOT/'services'/f'launcher.{args.host}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record=ROOT/'services'/f'workers.{args.host}.json'
    if record.exists():
        for row in json.loads(record.read_text()):
            try: os.kill(row['pid'],0)
            except ProcessLookupError: continue
            raise RuntimeError('Existing campaign worker is alive; refusing a duplicate pool')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    rows=[]
    for index in range(settings['cpu_pools'][args.host]['max_new_workers']):
        with (ROOT/'logs'/f'worker.{args.host}.{index}.log').open('a') as log:
            process=subprocess.Popen([settings['worker_python'],'-u',str(ROOT/'code/run_campaign_worker.py'),
                '--host',args.host,'--index',str(index)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rows.append(dict(index=index,pid=process.pid,preferred_method='bolt' if index%2==0 else 'semanticopt'))
    record.write_text(json.dumps(rows,indent=2));print(json.dumps(dict(host=args.host,workers=len(rows),pids=[r['pid'] for r in rows])))


if __name__=='__main__': main()
