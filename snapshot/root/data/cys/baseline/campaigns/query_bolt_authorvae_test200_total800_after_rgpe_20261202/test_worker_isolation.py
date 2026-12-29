import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import campaign_queue as q

class WorkerIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'logs').mkdir()
        self.spec=dict(host='Controller',slot=101,db_port=21301,optimizer_cpu=5)
        self.cfg=dict(workers=[self.spec],tasks=['query_a','query_b'])
        self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close)
        for name,value in [('ROOT',self.root),('LEASE_ROOT',self.root/'leases')]:self.stack.enter_context(patch.object(q,name,value))
        self.stack.enter_context(patch.object(q.socket,'gethostname',return_value=q.HOSTS['Controller']))
        self.stack.enter_context(patch.object(q,'verify',return_value=self.cfg))
        self.stack.enter_context(patch.object(q,'require_gate'))
        self.stack.enter_context(patch.object(q,'audit'))
        self.stack.enter_context(patch.object(q,'environment',return_value={}))
    def test_failed_task_quarantines_only_its_worker_and_stops_it(self):
        child=Mock(pid=12345);child.wait.return_value=1
        with patch.object(q,'database',return_value={}),patch.object(q.subprocess,'Popen',return_value=child) as start:
            q.worker('Controller',101)
        self.assertEqual(start.call_count,1)
        self.assertTrue(q.worker_quarantine('Controller',101).exists())
        self.assertTrue((self.root/'task_pauses/query_a.json').exists())
        self.assertFalse(q.worker_quarantine('Controller',102).exists())
        self.assertFalse((self.root/'task_pauses/query_b.json').exists())
        self.assertFalse((self.root/'PAUSE').exists())
    def test_database_start_failure_is_local(self):
        with patch.object(q,'database',side_effect=RuntimeError('IO failed')):
            with self.assertRaises(RuntimeError):q.worker('Controller',101)
        self.assertTrue(q.worker_quarantine('Controller',101).exists())
        self.assertFalse((self.root/'PAUSE').exists())
    def test_previously_quarantined_worker_does_not_start(self):
        q.isolate_worker('Controller',101,'query_a','known failed SQL')
        with patch.object(q,'database') as db:
            q.worker('Controller',101)
        db.assert_not_called()
    def test_many_failures_never_create_global_pause(self):
        for slot in range(10):q.isolate_worker('Controller',slot,'query_'+str(slot),'test')
        self.assertEqual(len(list((self.root/'worker_pauses/Controller').glob('*.json'))),10)
        self.assertFalse((self.root/'PAUSE').exists())

if __name__=='__main__':unittest.main()
