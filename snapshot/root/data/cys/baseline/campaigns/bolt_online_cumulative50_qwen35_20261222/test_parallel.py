import fcntl,json,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import generate_parallel as gp
from online_common import ROOT, generation_dir

class DurableGenerationTests(unittest.TestCase):
    def test_query_overcap_resumes_without_model_and_fills_distinct(self):
        task='CEB_5A925'
        original=generation_dir('query');manifest=json.loads((gp.OPS/'manifest.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'identity.json').write_text((original/'identity.json').read_text())
            with sqlite3.connect(original/(task+'.sqlite')) as src,sqlite3.connect(folder/(task+'.sqlite')) as dst:src.backup(dst)
            w=gp.Worker.__new__(gp.Worker)
            w.args=type('Args',(),dict(worker=0,batch_size=2))()
            w.manifest=manifest;w.manifest_hash=gp.sha(gp.OPS/'manifest.json');w.state=lambda *a,**k:None
            w.load=lambda *_:self.fail('Already over cap must never generate again')
            with patch.object(gp,'generation_dir',lambda *a:folder):w.task('query',task)
            result=json.loads((folder/(task+'.json')).read_text())
            self.assertEqual(len(result['items']),20)
            self.assertGreater(result['historical_attempts_above_cap'],0)
            self.assertGreater(result['random_fallback_plans'],0)
            self.assertEqual(result['model_plans']+result['random_fallback_plans'],20)
            self.assertFalse(result['evaluated'])
            # Replaying fallback after a crash produces the same accepted rows.
            ref,msg,excluded=gp.data('query',task)
            with sqlite3.connect(folder/(task+'.sqlite')) as db:items,seen=gp.replay(db,'query',task,ref,excluded)
            gp.random_fill(task,folder,items,seen,w.manifest_hash)
            self.assertEqual(items,result['items'])

    def test_task_lock_excludes_other_writer(self):
        with tempfile.TemporaryDirectory() as temp:
            with open(Path(temp)/'lock','a') as a,open(Path(temp)/'lock','a') as b:
                fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)

if __name__=='__main__':unittest.main()
