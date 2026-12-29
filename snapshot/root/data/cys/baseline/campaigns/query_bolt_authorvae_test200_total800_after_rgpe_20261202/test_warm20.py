import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
import run_lolbo as runner
import warm20
from single_method import Journal, UnresolvedMeasurement
CFG=json.loads((R/'recipe.json').read_text())
TASK=CFG['tasks'][0]
ORIGINAL=json.loads(Path(CFG['pool_path']).read_text())['tasks'][TASK]

class Warm20Test(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.j=Journal(self.folder/'runtime.sqlite',{'test':True});self.calls=0
    def tearDown(self):
        self.j.close();self.tmp.cleanup()
    def evaluate(self,plan):
        self.calls+=1;return dict(runtime=1.2,censored=False,status='OK')
    def run_warm(self):
        return warm20.complete_warm50(self.j,TASK,copy.deepcopy(ORIGINAL),self.evaluate,CFG,self.folder)
    def test_exact_budget_and_restart(self):
        rows=self.run_warm();self.assertEqual(len(rows),50);self.assertEqual(self.calls,20)
        self.assertEqual(rows[:30],ORIGINAL);self.assertIn('generation_provenance',rows[30])
        self.assertEqual(self.run_warm(),rows);self.assertEqual(self.calls,20)
        self.assertEqual(30+CFG['additional_warm_evaluations']+CFG['rounds']*CFG['batch_size'],800)
        self.assertEqual(CFG['rounds']*CFG['batch_size'],750)
    def test_completed_sql_before_state_commit_is_reused(self):
        put=self.j.put
        def fail(key,value):
            if key=='warm50_state':raise RuntimeError('simulated crash')
            put(key,value)
        with patch.object(self.j,'put',side_effect=fail):
            with self.assertRaises(RuntimeError):self.run_warm()
        self.assertEqual(self.calls,1);self.run_warm();self.assertEqual(self.calls,20)
    def test_unknown_sql_is_not_replayed(self):
        item=warm20.validated_additional(TASK,ORIGINAL,CFG)[0]
        self.j.put('measurement/warm20/0',dict(status='started',argument=dict(plan=item['plan'])))
        with self.assertRaises(UnresolvedMeasurement):self.run_warm()
        self.assertEqual(self.calls,0)
    def test_pause_is_safe(self):
        result=warm20.complete_warm50(self.j,TASK,ORIGINAL,self.evaluate,CFG,self.folder,paused=lambda:True)
        self.assertIsNone(result);self.assertEqual(self.calls,0)

if __name__=='__main__':unittest.main()
