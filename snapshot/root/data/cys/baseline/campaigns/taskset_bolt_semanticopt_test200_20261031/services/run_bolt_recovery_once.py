"""Bounded operator worker for three released BOLT proposals late in task order."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from campaign_io import verify_campaign
from recover_lost_results_once import TARGETS
from run_campaign_worker import run_task

if __name__ == '__main__':
    settings = json.loads((ROOT / 'settings.json').read_text())
    host = 'LLMOptimizer2'
    cpu = settings['cpu_pools'][host]['cpus'][0]
    os.sched_setaffinity(0, {cpu})
    os.nice(8)
    os.environ.update(SEMANTICOPT_HOST=host, ML_RUN_ID=settings['run_id'],
        ML_QWEN_POOL_CONFIG=str(ROOT / 'services/pool.json'), CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    worker = dict(name='LLMOptimizer2.manual-recovery', host=host, cpus=[cpu])
    signature = verify_campaign(ROOT)
    for task in TARGETS['bolt']:
        event = json.loads((ROOT / 'evidence/user-authorized-lost-result-recovery-20261031' /
                           ('bolt.' + task + '.json')).read_text())
        path = ROOT / 'results/bolt' / (task + '.sqlite')
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
            completed = db.execute('SELECT count(*) FROM rounds').fetchone()[0]
        if completed >= event['attempt']:
            continue
        try:
            outcome = run_task(task, 'bolt', worker, settings, signature)
            print(json.dumps(dict(task=task, at=time.time(), run_task_returned=outcome)), flush=True)
        except BlockingIOError:
            print(json.dumps(dict(task=task, at=time.time(), already_owned_by_existing_worker=True)), flush=True)
