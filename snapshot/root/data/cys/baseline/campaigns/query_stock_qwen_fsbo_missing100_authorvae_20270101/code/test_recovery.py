import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from component_grammar import ComponentGrammar
from query_data import definition, canonicalize, plan_key, task_description
from random_plans import query_proposal
from single_method import Journal, observed, UnresolvedMeasurement, selector
from method import optimize, SafePause
from warm import warm_start

ROOT=Path(__file__).resolve().parents[1]
RECIPE=json.loads((ROOT/'recipe.json').read_text())
POLICY=json.loads((ROOT/'batch_policy.json').read_text())
TASK='CEB_10A19'


def measurement():return dict(runtime=2.0,censored=False,status='completed')


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d,c,_,_=definition(TASK)
        rng=random.Random(812)
        plans={}
        while len(plans)<100:
            p=canonicalize(TASK,query_proposal(d,c,rng)['plan'],strict=True)
            plans[plan_key(p)]=p
        cls.plans=list(plans.values())
        cls.pool=[observed(p,measurement(),i,'test') for i,p in enumerate(cls.plans[:30])]

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.j=Journal(Path(self.tmp.name)/'runtime.sqlite',dict(test=self.id()))

    def tearDown(self):
        self.j.close()
        self.tmp.cleanup()

    def test_fresh_warm_random_completion_and_exact_resume(self):
        recipe=copy.deepcopy(RECIPE)
        recipe['warm_start']['maximum_samples']=3
        generated=[];evaluated=[]
        def gen(req):generated.append(req);return dict(text='invalid')
        def ev(plan):evaluated.append(plan);return measurement()
        result=warm_start(self.j,TASK,recipe,gen,ev)
        self.assertEqual(len(generated),3)
        self.assertEqual(len(evaluated),30)
        self.assertEqual(len({plan_key(p) for p in evaluated}),30)
        self.assertTrue(all(r['source_phase']=='warm_random' for r in result['rows']))
        warm_start(self.j,TASK,recipe,gen,ev)
        self.assertEqual(len(evaluated),30)

    def test_frozen_batch_drain_resume_does_not_remeasure(self):
        generated=[];evaluated=[];pause=[False]
        def gen(req):
            self.assertEqual(json.loads(req['messages'][1]['content'])['current_best_runtime'],2.0)
            generated.append(req)
            return dict(text=json.dumps(dict(plan=self.plans[29+len(generated)])))
        def ev(plan):
            self.assertEqual(len(generated),10)
            evaluated.append(plan_key(plan))
            if len(evaluated)==3:pause[0]=True
            return measurement()
        with self.assertRaises(SafePause):
            optimize(self.j,TASK,RECIPE,POLICY,self.pool,gen,ev,None,
                     stop_after=1,paused=lambda:pause[0])
        pause[0]=False
        result=optimize(self.j,TASK,RECIPE,POLICY,self.pool,gen,ev,None,
                        stop_after=1,paused=lambda:False)
        self.assertEqual(len(generated),10)
        self.assertEqual(len(evaluated),len(set(evaluated)))
        self.assertEqual(len(evaluated),10)
        self.assertEqual(len(result['rows']),40)
        self.assertIsNone(result['events'][0]['retrieval'])

    def test_budget_counts_warm30_and_stops_at_800(self):
        rows=copy.deepcopy(self.pool)
        rows.extend(dict(rows[0],observation_index=i) for i in range(30,790))
        self.j.put('optimization_state',dict(rows=rows,events=[dict(selected_arm='fsbo')]*76,
                                             selector=selector()))
        measured=[]
        def fsbo(*args):return dict(plans=self.plans[30:40],diagnostics={})
        def ev(plan):measured.append(plan);return measurement()
        with patch('method.select_arm',return_value=('fsbo',{})):
            state=optimize(self.j,TASK,RECIPE,POLICY,self.pool,None,ev,fsbo)
            optimize(self.j,TASK,RECIPE,POLICY,self.pool,None,ev,fsbo)
        self.assertEqual(len(state['rows']),800)
        self.assertEqual(len(state['events']),77)
        self.assertEqual(len(measured),10)

    def test_uncertain_sql_is_held_without_replay(self):
        calls=[]
        def fail():calls.append(1);raise ConnectionResetError('unknown SQL outcome')
        with self.assertRaises(ConnectionResetError):
            self.j.once('sql',dict(plan=[1]),fail,measurement=True)
        with self.assertRaises(UnresolvedMeasurement):
            self.j.once('sql',dict(plan=[1]),fail,measurement=True)
        self.assertEqual(len(calls),1)

    def test_worker_pause_preserves_resumability(self):
        import run
        root=Path(self.tmp.name)/'worker'
        (root/'evidence').mkdir(parents=True)
        (root/'evidence/test.slot00.json').write_text('{"profile_sha256":"test"}')
        lane=dict(pgdata=str(root/'database'))
        with patch.object(run,'ROOT',root),patch.object(run,'verify'), \
             patch.object(run,'lane_for',return_value=lane),patch.object(run,'configure'), \
             patch.object(run,'inspect_lane'),patch.object(run,'completed',return_value=False), \
             patch.object(run,'read',return_value=dict(tasks=[TASK])), \
             patch.object(run,'run_task',side_effect=SafePause('requested pause')):
            run.worker('test',0)
        self.assertFalse((root/'tasks'/TASK/'error.json').exists())

    def test_stock_models_and_frozen_author_vae(self):
        self.assertEqual(len(RECIPE['tasks']),100)
        self.assertEqual(len(RECIPE['missing_priority_tasks']),20)
        self.assertEqual(RECIPE['tasks'][:20],RECIPE['missing_priority_tasks'])
        self.assertTrue(all(v['identity']['adapter'] is None for v in RECIPE['models'].values()))
        cfg=json.loads((ROOT/'fsbo_recipe.json').read_text())
        self.assertEqual(cfg['representation'],'frozen_author_VAE_posterior_mean_64')
        self.assertFalse(cfg['update_e2e'])
        self.assertEqual(cfg['n_candidates'],5000)

    def test_component_grammar_strict_roundtrip(self):
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(RECIPE['models']['orpo']['checkpoint'],local_files_only=True)
        eos=tokenizer.convert_tokens_to_ids('<|im_end|>')
        rng=random.Random(38)
        for task in [TASK,'CEB_6A375','CEB_2C202','CEB_11B76']:
            for _ in range(10):
                grammar=ComponentGrammar(tokenizer,task_description(task)['constraints']['aliases'],0,eos)
                tokens=[]
                for step in range(1024):
                    token=rng.choice(grammar(0,np.asarray(tokens,dtype=int)))
                    if token==eos:break
                    tokens.append(token)
                else:self.fail('Grammar failed to terminate')
                parsed=json.loads(tokenizer.decode(tokens))
                canonicalize(task,parsed['plan'],strict=True)


if __name__=='__main__':unittest.main()
