import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import runtime
class Isolation(unittest.TestCase):
 def test_failed_task_does_not_stop_later_tasks(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);tasks=['bad','healthy1','healthy2']
   runtime.atomic(root/'allocation.json',dict(hosts={'test':dict(slots=[dict(slot=0,optimizer_cpu=3,postgres_cpus=[0,1,2],db_port=25800,pgdata=str(root/"pgdata"))],reserve_gib=0)}))
   runtime.atomic(root/'infrastructure/test.w00.json',dict(ready=True));(root/'logs').mkdir()
   launches=[]
   class Proc:
    pid=123
    def __init__(self,cmd,**kwargs):
     self.task=cmd[cmd.index('--task')+1];launches.append(self.task)
     if self.task!='bad':runtime.atomic(root/'runs'/self.task/'complete.json',dict(status='complete'))
    def poll(self):return 1 if self.task=='bad' else 0
   class Args:host='test'
   with patch.object(runtime,'R',root),patch.object(runtime,'verify',return_value={'tasks':tasks}),patch.object(runtime,'env',return_value={}),patch.object(runtime.subprocess,'Popen',Proc),patch.object(runtime.time,'sleep'),patch.object(runtime.signal,'signal'):
    runtime.host(Args())
   self.assertEqual(launches,tasks)
   self.assertTrue((root/'runs/bad/failed.json').exists())
   self.assertTrue(all((root/'runs'/t/'complete.json').exists() for t in tasks[1:]))
   self.assertFalse((root/'PAUSE').exists());self.assertFalse((root/'STOP').exists())
if __name__=='__main__':unittest.main()
