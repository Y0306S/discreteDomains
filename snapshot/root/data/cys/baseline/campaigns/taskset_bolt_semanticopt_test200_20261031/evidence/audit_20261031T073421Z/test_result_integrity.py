import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from campaign_io import (InfrastructureError,TaskStore,canonical,save_child_result,sha,verify_campaign)
from result_integrity import prepare_result
from run_taskset_semanticopt import settle_task


class ResultIntegrity(unittest.TestCase):
    def test_successful_validation_score_survives_nan_test_metric(self):
        measured=dict(status='success',objective=.25,perf=-.25,normalized_score=.75,
            info=dict(mean_final_test_loss=float('nan'),replica_details=[dict(final_test_loss=float('inf'))]))
        result=prepare_result(measured)
        self.assertEqual((result['objective'],result['perf'],result['status']),(.25,-.25,'success'))
        self.assertIsNone(result['info']['mean_final_test_loss'])
        self.assertEqual(result['nonfinite_diagnostics'],[
            dict(path=['info','mean_final_test_loss'],value='nan'),
            dict(path=['info','replica_details',0,'final_test_loss'],value='inf')])
        self.assertIsInstance(json.loads(canonical(result)),dict)
        self.assertNotEqual(measured['info']['mean_final_test_loss'],measured['info']['mean_final_test_loss'])

    def test_nonfinite_success_objective_never_becomes_score(self):
        for score in (float('nan'),float('inf'),-float('inf'),None):
            result=prepare_result(dict(status='success',objective=score,perf=score,normalized_score=score))
            self.assertEqual(result['status'],'failure')
            for key in ('objective','perf','normalized_score'):self.assertNotIn(key,result)
            canonical(result)

    def test_failed_and_timeout_attempts_remain_unscored(self):
        for status in ('failure','timeout'):
            result=prepare_result(dict(status=status,info=dict(cost=float('nan'),loss=-float('inf'))))
            self.assertEqual(result['status'],status)
            self.assertNotIn('objective',result)
            self.assertEqual(result['info'],dict(cost=None,loss=None))
            canonical(result)

    def test_finite_result_is_unchanged(self):
        result=dict(status='success',objective=.123,perf=-.123,info=dict(metric=[1.,2.,3.]))
        self.assertEqual(prepare_result(result),result)

    def test_child_commit_and_resume_do_not_reevaluate(self):
        class Optimizer:
            trial_cnt=0
            _decisions=[]
            def state(self):return dict(trial_cnt=self.trial_cnt)
            def restore(self,state):self.trial_cnt=state['trial_cnt']
            def observe(self,p,result):
                assert result['objective']==.4 and result['info']['test_loss'] is None
                self.trial_cnt+=1
        class Client:
            calls=0
            def restore_inference_state(self,s):pass
            def inference_state(self):return None
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'task.sqlite';store=TaskStore(path,{'test':'resume'})
            store.put('pending',dict(proposal=dict(config={'x':1}),decisions=[],optimizer=dict(trial_cnt=0),inference=None,extractor_calls=0))
            store.put('evaluation_started',{'attempt':1})
            save_child_result(path,dict(status='success',objective=.4,perf=-.4,info={'test_loss':float('nan')}))
            for _ in range(2):
                opt=Optimizer();settle_task(store,opt,Client(),Client(),lambda *_:self.fail('Repeated oracle evaluation'),1)
                self.assertEqual(opt.trial_cnt,1)
                self.assertEqual(len(store.rows()),1)
            self.assertEqual(store.get('completion')['attempts'],1)
            store.close()

    def revision_fixture(self,root):
        (root/'protocol.json').write_text('original protocol')
        (root/'engine.py').write_text('before')
        base={name:sha(root/name) for name in ('protocol.json','engine.py')}
        (root/'checksums.json').write_text(json.dumps(base))
        signature=verify_campaign(root)
        (root/'engine.py').write_text('after')
        revision=dict(protocol_sha256=base['protocol.json'],files={'engine.py':dict(before=base['engine.py'],after=sha(root/'engine.py'))})
        (root/'maintenance_revisions.json').write_text(json.dumps(dict(revisions=[revision])))
        return signature,revision

    def test_maintenance_keeps_existing_ledger_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);signature,revision=self.revision_fixture(root)
            store=TaskStore(root/'task.sqlite',dict(campaign=signature));store.close()
            self.assertEqual(verify_campaign(root),signature)
            store=TaskStore(root/'task.sqlite',dict(campaign=verify_campaign(root)));store.close()
            (root/'engine.py').write_text('unregistered edit')
            with self.assertRaises(InfrastructureError):verify_campaign(root)

    def test_maintenance_rejects_broken_history_or_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,revision=self.revision_fixture(root)
            revision['files']['engine.py']['before']='wrong'
            (root/'maintenance_revisions.json').write_text(json.dumps(dict(revisions=[revision])))
            with self.assertRaises(InfrastructureError):verify_campaign(root)
            revision['protocol_sha256']='wrong'
            (root/'maintenance_revisions.json').write_text(json.dumps(dict(revisions=[revision])))
            with self.assertRaises(InfrastructureError):verify_campaign(root)


if __name__=='__main__':unittest.main(verbosity=2)
