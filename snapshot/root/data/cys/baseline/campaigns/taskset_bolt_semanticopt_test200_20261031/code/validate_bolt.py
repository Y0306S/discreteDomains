"""Eleven measured rounds: ten new learned starts and the first real LOLBO proposal."""
import json
import os
from pathlib import Path
import sqlite3
import time
from campaign_io import TaskStore
from run_taskset_semanticopt import run_bounded,settle_task

ROOT=Path(__file__).resolve().parents[1]
os.sched_setaffinity(0,{56})
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',SEMANTICOPT_HOST='LLMOptimizer2')
import torch
from bolt_taskset_optimizer import BOLTTaskSetOptimizer
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec


class NoInference:
    calls=0
    def inference_state(self):return None
    def restore_inference_state(self,state):pass


settings=json.loads((ROOT/'settings.json').read_text())
task=min(json.loads((ROOT/'assets/tasks.json').read_text()),key=lambda t:t['historical_mean_seconds'])['task_id']
with sqlite3.connect(ROOT/'starts'/f'{task}.sqlite') as db:
    starts=[json.loads(p) for p, in db.execute('SELECT payload FROM rounds ORDER BY attempt')]
assert len(starts)==10
space=cs_from_spec(json.loads((ROOT/'assets/schema.json').read_text()))
path=ROOT/'evidence/live_bolt.sqlite'
store=TaskStore(path,dict(task=task,probe='ten_plus_one_real_lolbo'))
optimizer=BOLTTaskSetOptimizer(space,starts,lambda row:optimizer._decisions.append(row))
optimizer._decisions=[]
torch.set_num_threads(1)


def evaluate(config,checkpoint):
    request=dict(campaign=str(ROOT),database=str(path),task_id=task,configuration=config,threads=1,scratch_root=settings['scratch_root'])
    result=run_bounded([settings['worker_python'],'-B',str(ROOT/'code/evaluate_taskset.py')],request,2400,checkpoint)
    print(json.dumps(dict(event='bolt_measured',status=result['status'],objective=result.get('objective'),elapsed=result['elapsed_seconds'])),flush=True)
    return result


settle_task(store,optimizer,NoInference(),NoInference(),evaluate,11)
rows=store.rows()
assert len(rows)==11 and all(r['status']=='success' for r in rows)
assert all(r['proposal']['phase']=='learned_initialization' for r in rows[:10])
assert rows[-1]['proposal']['supplier']=='lolbo'
assert optimizer.study.sampler._model is not None
evidence=dict(status='passed',task=task,learned_starts=10,measured_evaluations=11,successful=11,
    bo_supplier=rows[-1]['proposal']['supplier'],diagnostics=optimizer.study.sampler.diagnostics(),completed=time.time())
(ROOT/'evidence/bolt_live_validation.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence),flush=True)
store.close()
