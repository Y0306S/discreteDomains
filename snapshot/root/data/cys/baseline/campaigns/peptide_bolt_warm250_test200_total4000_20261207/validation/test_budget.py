import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import task as runner
bo=runner.bo
spec=importlib.util.spec_from_file_location('baseline_tests',runner.ROOT/'tests/domains/test_verified_peptide_bo.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

class BudgetTests(unittest.TestCase):
    def fake(self):
        state=old.fake_state()
        state.objective.xs_to_scores_dict={'AAAA':-2.,'AAAC':-1.}
        state.tr_state.restart_triggered=False
        state.model=torch.nn.Linear(256,1)
        state.c_models=[torch.nn.Linear(256,1)]
        state.mll=lambda prediction,y:-((prediction.squeeze(-1)-y)**2).mean()
        state.c_mlls=[state.mll]
        def update(z,y,xs,cs,acquisition):
            state.train_x+=xs
            state.train_y=torch.cat([state.train_y,y.reshape(-1,1)])
            state.train_z=torch.cat([state.train_z,z])
            state.train_c=torch.cat([state.train_c,cs])
        state.update_next=update
        return state
    def test_cached_repeats_and_recenter_share_the_exact_fresh_budget(self):
        state=self.fake()
        progress=dict(rounds=0,proposals=0,recenter_proposals=0,fresh_evaluations=0,cache_hits=0,acquisition_fresh=0,recenter_fresh=0,events=0,seconds=0.,recenter_plan={'cursor':0},recenter_optimizer=None)
        recipe=dict(initialization=2,proposals=10**12,fresh_budget=2,references={'pep_000':'AAAA'},similarity=.75,learning_rate=.001)
        rows=[{},{}]
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for phase,seq in [('acquisition',['AAAA','AACA','AACA']),('recenter',['AAAC','ACAA'])]:
                accepted=runner.protocol.bounded_prefix(seq,state.objective.xs_to_scores_dict,recipe['fresh_budget']-progress['fresh_evaluations'])
                state.objective.query_oracle=lambda xs:[-3.]*len(xs)
                state.objective.compute_constraints=lambda xs:torch.zeros(len(xs),1)
                scored=bo.score_batch(state.objective,accepted)
                # Recovery starts with the pre-event cache and call count.
                for s in scored['new_scores']:del state.objective.xs_to_scores_dict[s]
                state.objective.num_calls-=scored['fresh_evaluations']
                pending=dict(phase=phase,sequences=accepted,z=torch.zeros(len(accepted),256),scored=scored,next_cursor=2)
                bo.atomic_torch(directory/'pending.pt',pending)
                with patch.object(bo,'score_batch',side_effect=AssertionError('Saved scores must not be replayed')):
                    runner.commit_pending(state,{'task':'pep_000'},progress,rows,pending,directory,recipe)
            self.assertEqual(progress['fresh_evaluations'],2)
            self.assertEqual(progress['cache_hits'],3)
            self.assertEqual(progress['recenter_fresh'],1)
            self.assertEqual(len(state.objective.xs_to_scores_dict),4)
            self.assertEqual(runner.protocol.bounded_prefix(['AAAA','ACAA','AACC'],state.objective.xs_to_scores_dict,0),['AAAA','ACAA'])
    def test_uncertain_oracle_attempt_cannot_be_silently_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(bo,'score_batch',side_effect=AssertionError('No oracle call allowed')):
                with self.assertRaisesRegex(RuntimeError,'Unresolved oracle'):
                    runner.commit_pending(None,{}, {},[],{'attempts':1},Path(tmp),{})

if __name__=='__main__':unittest.main(verbosity=2)
