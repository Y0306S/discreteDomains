"""Behavioral parity against frozen ML source plus TaskSet resume/budget checks."""
import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

import optuna
import torch
from ConfigSpace import ConfigurationSpace, Constant
from scipy.stats import norm
from campaign_io import canonical
from mindware.components.optimizers.strict_recommendation import StrictRecommendationResolver, decode_object
from mindware.components.optimizers.semanticopt_protocol import finite_number
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
from mindware.components.optimizers.lolbo_sampler import LOLBOTurboSampler
from semanticopt_taskset_optimizer import SemanticOptOptimizer, weighted_ei
from bolt_taskset_optimizer import BOLTTaskSetOptimizer
from taskset_optuna import _suggest_optuna
from test_prepared import FakeClient

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT.parent / 'ml_bolt_132_20261005/code/mindware/components/optimizers'
SEM = ROOT.parent / 'ml_semanticopt_132_20261005/code/mindware/components/optimizers'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        cls.space = cs_from_spec(json.loads((ROOT / 'assets/schema.json').read_text()))
        cls.default = dict(cls.space.get_default_configuration())

    def test_ml_lolbo_numeric_proposals_and_gp_match(self):
        # Load the actual frozen port, not the TaskSet extension, for the ML side.
        key = 'mindware.components.optimizers.lolbo_turbo_port'
        current = sys.modules[key]
        old_port = load('frozen_ml_port', ML / 'lolbo_turbo_port.py')
        sys.modules[key] = old_port
        try:
            old = load('frozen_ml_sampler', ML / 'lolbo_sampler.py')
        finally:
            sys.modules[key] = current
        from optuna.distributions import FloatDistribution, CategoricalDistribution
        dists = dict(x=FloatDistribution(.001,1.,log=True), mode=CategoricalDistribution(['a','b']))
        studies = [optuna.create_study(sampler=cls(seed=1,device='cpu'))
                   for cls in (old.LOLBOTurboSampler, LOLBOTurboSampler)]
        for study in studies:
            for i in range(10):
                params = dict(x=.01+.05*i, mode=['a','b'][i%2])
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=(i-3)**2/100))
        for i in range(21):
            proposals = []
            for study in studies:
                torch.manual_seed(100+i)
                trial = study.ask()
                cfg = dict(x=trial.suggest_float('x',.001,1.,log=True), mode=trial.suggest_categorical('mode',['a','b']))
                proposals.append(cfg)
                study.tell(trial, (cfg['x']-.2)**2 + .01*(cfg['mode']=='b'))
            self.assertEqual(proposals[0], proposals[1])
        for a,b in zip(studies[0].sampler._model.parameters(), studies[1].sampler._model.parameters()):
            self.assertTrue(torch.equal(a,b))

    def test_taskset_gp_checkpoint_pending_batch_and_refit(self):
        self.space.seed(1)
        starts = [dict(config=dict(self.space.sample_configuration())) for _ in range(10)]
        a = BOLTTaskSetOptimizer(copy.deepcopy(self.space), starts, lambda _: None)
        for i in range(10):
            a.observe(a._suggest(), dict(status='success', objective=.9-i*.04))
        first = a._suggest()
        self.assertEqual(first['supplier'], 'lolbo')
        a.observe(first, dict(status='success',objective=.3))
        self.assertEqual(len(a.study.sampler._pending),9)
        b = BOLTTaskSetOptimizer(copy.deepcopy(self.space), starts, lambda _:None)
        b.restore(a.state())
        for i in range(12):
            pa,pb = a._suggest(),b._suggest()
            self.assertEqual(pa,pb)
            result = dict(status='success', objective=.2+i*.001)
            a.observe(pa,result); b.observe(pb,result)
        self.assertEqual(a.study.sampler._n_seen,b.study.sampler._n_seen)
        self.assertGreater(a.study.sampler._n_seen,10)

    def test_bolt_exact_10_plus_90_attempts_including_failures(self):
        starts = [dict(config=self.default) for _ in range(10)]
        opt = BOLTTaskSetOptimizer(copy.deepcopy(self.space), starts, lambda _:None)
        # All-failure path also verifies no fabricated GP observations or extra init budget.
        phases = []
        for i in range(100):
            p = opt._suggest(); phases.append(p['phase'])
            opt.observe(p,dict(status='timeout' if i%2 else 'failure'))
        self.assertEqual(phases.count('learned_initialization'),10)
        self.assertEqual(phases.count('bo'),90)
        self.assertEqual(opt.trial_cnt,100)
        self.assertEqual(sum(t.state==optuna.trial.TrialState.COMPLETE for t in opt.study.trials),0)

    def test_bolt_strict_repair_matches_frozen_ml(self):
        frozen=load('frozen_bolt_strict', ML/'strict_recommendation.py')
        bad=dict(self.default)
        bad[next(k for k in bad if k!='optimizer_family')]=-999
        for value in [self.default,bad,{},dict(optimizer_family='nadamw_grid'),dict(optimizer_family='nadamw_grid', **{'nadamw_grid:use_nesterov':True})]:
            configs=[]
            for cls in (frozen.StrictRecommendationResolver,StrictRecommendationResolver):
                configs.append(dict(cls(self.space,default_on_error=True).resolve(canonical(value))))
            self.assertEqual(configs[0],configs[1])

    def test_semantic_selection_repair_and_refresh_match_frozen_ml(self):
        tree = ast.parse((SEM / 'semanticopt_optimizer.py').read_text())
        kept = []
        for node in tree.body:
            if isinstance(node,ast.FunctionDef):
                kept.append(node)
            elif isinstance(node,ast.ClassDef) and node.name=='SemanticOptOptimizer':
                node.bases=[]
                node.body=[n for n in node.body if not isinstance(n,ast.FunctionDef) or n.name not in ('__init__','_after_observation','_messages')]
                kept.append(node)
        ns=dict(copy=copy,json=json,math=math,norm=norm,decode_object=decode_object,finite_number=finite_number)
        exec(compile(ast.Module(body=kept,type_ignores=[]),'frozen_ml_semantic','exec'),ns)
        old = ns['SemanticOptOptimizer']
        # Both see an identical fixture space and prompt; only domain prompt assembly differs.
        space=copy.deepcopy(self.space); space.add_hyperparameter(Constant('algorithm','fixture'))
        default=dict(space.get_default_configuration())
        good=dict(next_configuration=default,mean=.2,std=.1,failure_probability=.2)
        cases = [[good,dict(good,mean=.6)], [good,{}, {}, {}], [{},{},{},{},{}],
                 [dict(good,next_configuration={'optimizer_family':'nadamw_grid','algorithm':'fixture'}),good,good,{}]]
        for had_failure in (False,True):
            for replies in cases:
                results=[]
                for cls in (old,SemanticOptOptimizer):
                    obj=cls.__new__(cls); obj.config_space=space; obj.fixed_algorithm='fixture'
                    obj.llm_client=FakeClient(copy.deepcopy(replies))
                    obj.resolver=StrictRecommendationResolver(space,default_on_error=True)
                    obj._record_decision=lambda _:None; obj._messages=lambda:[dict(role='system',content='fixture'),dict(role='user',content='fixture')]
                    obj.semantic_history=[dict(status='success',objective=.8)]*5 + ([dict(status='failure')] if had_failure else [])
                    obj.trial_cnt=len(obj.semantic_history); obj.semantic_initial=[]
                    results.append((obj._suggest(),obj.llm_client.counter))
                self.assertEqual(results[0],results[1])
        for args in [(0.2,.1,.3,.8),(.9,0,0,.8),(.2,0,.5,.8)]:
            self.assertEqual(ns['weighted_ei'](*args),weighted_ei(*args))


if __name__=='__main__':
    unittest.main(verbosity=2)
