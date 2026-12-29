"""Separate diagnostic measurement; never edits or resumes the paused benchmark attempt."""
from pathlib import Path
import sys,json,sqlite3,os,time
ROOT=Path(__file__).resolve().parents[2];AUDIT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'code'))
from campaign_io import TaskStore
from run_taskset_semanticopt import run_bounded
os.sched_setaffinity(0,{57})
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',SEMANTICOPT_HOST='LLMOptimizer2')
task='losg_tasks_family_seed96'
with sqlite3.connect(ROOT/'results/bolt'/f'{task}.sqlite') as db:
 state={k:json.loads(v) for k,v in db.execute('SELECT key,value FROM state')}
assert state.get('paused') and 'Out of range float values' in state['paused']['error']
settings=json.loads((ROOT/'settings.json').read_text());path=AUDIT/'writer_diagnostic.sqlite'
store=TaskStore(path,dict(probe='independent serialization diagnostic',source_task=task,source_method='bolt'))
request=dict(campaign=str(ROOT),database=str(path),task_id=task,configuration=state['pending']['proposal']['config'],threads=1,scratch_root=settings['scratch_root'])
result=run_bounded([settings['worker_python'],'-B',str(ROOT/'code/evaluate_taskset.py')],request,2400,store)
report=dict(at=time.time(),purpose='Independent diagnostic draw; paused production outcome stays unknown',source_task=task,config=request['configuration'],result=result)
(AUDIT/'writer_diagnostic.json').write_text(json.dumps(report,indent=2));store.close()
print(json.dumps(dict(status=result['status'],objective=result.get('objective'),nonfinite=result.get('nonfinite_diagnostics'),elapsed=result['elapsed_seconds']),indent=2))
