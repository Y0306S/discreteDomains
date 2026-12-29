import sys,json,os,unittest,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from supervisor import load

class ParallelTests(unittest.TestCase):
 def test_all200_tasks_and_all188_cpu_quota_are_assigned_once(self):
  a=load(ROOT/'allocation.json');tasks=[t for s in a['hosts'].values() for t in s['tasks']]
  self.assertEqual(len(tasks),200);self.assertEqual(len(set(tasks)),200)
  total=0
  for s in a['hosts'].values():
   flat=[c for g in s['cpu_groups'] for c in g]
   self.assertEqual(len(set(flat)),len(flat));self.assertEqual(set(flat),set(s['cpus']))
   self.assertFalse(set(flat)&set(s.get('support_cpu_ids',[])))
   self.assertEqual(len(flat)+len(s.get('support_cpu_ids',[])),s['cpu_quota'])
   total+=len(flat)+len(s.get('support_cpu_ids',[]))
  self.assertEqual(total,188)
 def test_cpu_and_blas_threads_are_applied_to_real_tensor_work(self):
  code='''import sys,os,json
sys.path.insert(0,sys.argv[1]);from parallel_task import configure
cpus=sorted(os.sched_getaffinity(0))[:3];limits=configure(cpus)
import torch
from threadpoolctl import threadpool_info
x=torch.randn(512,512);y=x@x.T
assert torch.isfinite(y).all()
assert torch.get_num_threads()==3
assert set(os.sched_getaffinity(0))==set(cpus)
assert all(set(os.sched_getaffinity(int(t.name)))<=set(cpus) for t in __import__('pathlib').Path('/proc/self/task').iterdir())
assert all(p['num_threads']==3 for p in threadpool_info())
print(json.dumps(dict(cpus=cpus,torch_threads=torch.get_num_threads(),blas=threadpool_info())))
'''
  out=subprocess.check_output([sys.executable,'-c',code,str(ROOT/'code')],text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
  print(out)

if __name__=='__main__':unittest.main(verbosity=2)
