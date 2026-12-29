"""One measured CPU evaluation and broker reachability check on host 4."""
import json
import os
from pathlib import Path
from campaign_io import TaskStore
from run_taskset_semanticopt import run_bounded
from qwen_inference_transport import http_json

ROOT=Path(__file__).resolve().parents[1]
os.sched_setaffinity(0,{3})
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SEMANTICOPT_HOST='LLMOptimizer4')
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
settings=json.loads((ROOT/'settings.json').read_text())
space=cs_from_spec(json.loads((ROOT/'assets/schema.json').read_text()))
task=min(json.loads((ROOT/'assets/tasks.json').read_text()),key=lambda t:t['historical_mean_seconds'])['task_id']
path=ROOT/'evidence/remote_eval.sqlite'
store=TaskStore(path,{'task':task,'probe':'host4_oracle'})
result=store.get('evaluation_result')
if result is None:
    if store.get('evaluation_started'):raise RuntimeError('Unknown remote probe outcome')
    request=dict(campaign=str(ROOT),database=str(path),task_id=task,configuration=dict(space.get_default_configuration()),threads=1,scratch_root=settings['scratch_root'])
    result=run_bounded([settings['worker_python'],'-B',str(ROOT/'code/evaluate_taskset.py')],request,2400,store)
health=http_json('http://127.0.0.1:19020/health',timeout=20)
evidence=dict(status='passed' if result['status']=='success' and health['ready'] else 'failed',task=task,result=result,broker_ready=health['ready'])
(ROOT/'evidence/remote_validation.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence),flush=True)
store.close()
if evidence['status']!='passed':raise RuntimeError('Remote live validation failed')
