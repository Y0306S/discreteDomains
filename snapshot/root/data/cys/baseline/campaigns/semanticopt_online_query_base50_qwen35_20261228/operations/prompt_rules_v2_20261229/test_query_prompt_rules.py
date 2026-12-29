"""Check rules against the real codec, plus durable legacy/new prompt replay."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'code'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/root/data/cys/logs/query_train800_author_fixed_20261004/native')
from codec.codec import AliasesCodec
from protocol import canonical, validate_query_plan
from query_prompt_rules import enrich_query_context, POLICY_VERSION, POLICY_SHA256
from batch import batch_messages, ensure_batch
import evaluate


class QueryPromptTests(unittest.TestCase):
    def setUp(self):
        self.definition = SimpleNamespace(all_tables=['a', 'b', 'unused'],
                                          query_tables=[('a', 2), ('b', 1)])
        self.codec = AliasesCodec(self.definition.all_tables)
        self.context = dict(task_id='aliases', table_symbols={'0':'a','1':'b','2':'unused'},
                            query_tables=self.definition.query_tables)
        self.plan = [0, 1, 1, 1, 2, 0, 1, 0, 2, 1]
        self.initial = [dict(configuration=dict(plan=self.plan), objective=1.,
                             status='success', censored=False)]

    def test_prompt_exact_counts_pairs_and_real_canonical_plan(self):
        validate_query_plan(self.plan, self.definition, self.codec)
        messages = batch_messages(self.context, self.initial, [], 750, 10, [], [], 32, 10)
        payload = json.loads(messages[1]['content'])
        rules = payload['query_plan_rules']
        self.assertEqual(rules['version'], POLICY_VERSION)
        self.assertEqual(rules['policy_sha256'], POLICY_SHA256)
        self.assertEqual(rules['allowed_table_alias_pairs'], [[0,1],[0,2],[1,1]])
        self.assertEqual((rules['table_occurrences'], rules['required_join_groups'],
                          rules['required_plan_integers']), (3, 2, 10))
        self.assertIn('LEFT representative', rules['canonical_representatives'])
        self.assertIn('TWO DIFFERENT', rules['components'])
        self.assertEqual(payload['requested_configurations'], 10)
        self.assertNotIn('query_plan_rules', self.context)  # do not mutate shared state

    def test_documented_bad_cases_remain_rejected(self):
        cases = [self.plan+[0,1,0,2,2], self.plan[:-1],
                 [0,0]+self.plan[2:], [2,1]+self.plan[2:],
                 self.plan[:4]+[0]+self.plan[5:],
                 [0,1,0,2,2,0,1,0,2,1],  # same component
                 [0,1,1,1,2,1,1,0,2,1],  # noncanonical left representative
                 [True]+self.plan[1:], [0.0]+self.plan[1:]]
        for plan in cases:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate_query_plan(plan, self.definition, self.codec)

    def test_representatives_allow_bushy_independent_branches(self):
        definition=SimpleNamespace(all_tables=['a','b','c','d'],
                                   query_tables=[('a',1),('b',1),('c',1),('d',1)])
        codec=AliasesCodec(definition.all_tables)
        for plan in ([0,1,1,1,2,2,1,3,1,3,0,1,2,1,1],
                     [2,1,3,1,3,0,1,1,1,2,0,1,2,1,1]):
            validate_query_plan(plan, definition, codec)

    def test_peptide_prompt_unchanged(self):
        context=dict(reference_sequence='ACDEFGHIK')
        payload=json.loads(batch_messages(context,self.initial,[],50,1,[],[],32)[1]['content'])
        self.assertNotIn('query_plan_rules', payload)

    def test_journaled_legacy_response_is_replayed_without_relabeling(self):
        self.check_batch(legacy=True)

    def test_new_request_records_actual_policy_and_completed_batch_replays(self):
        self.check_batch(legacy=False)

    def test_fallback_records_policy_of_rejected_llm_attempt(self):
        self.check_batch(legacy=False, fallback=True)

    def check_batch(self, legacy, fallback=False):
        recipe = json.loads((ROOT/'recipe.json').read_text())
        recipe=copy.deepcopy(recipe)
        recipe['batch_policy'].update(size=1,max_requests=1)
        calls=[]
        new_plan=self.plan.copy();new_plan[4]=3
        response=json.dumps({'1':self.plan if fallback else new_plan})
        def validate(config):
            validate_query_plan(config['plan'],self.definition,self.codec)
        validate.sample_random=lambda rng:dict(plan=new_plan)
        class Tokenizer:
            def apply_chat_template(self,*args,**kwargs): return 'prompt'
            def __call__(self,*args,**kwargs): return {'input_ids':[1]}
        class Client:
            state={'counter':1}
            last_response=None
            def complete_messages(self,*args,**kwargs):
                calls.append(1);return response
        with tempfile.TemporaryDirectory() as tmp:
            db=evaluate.connect(Path(tmp))
            saved=None
            if legacy:
                saved=dict(messages=[dict(role='system',content='original system'),
                    dict(role='user',content=canonical(self.context))],
                    settings=recipe['generation'],response=response)
                with db:evaluate.put(db,'batch_request_0_0',saved)
            batch=ensure_batch(db,evaluate.get,evaluate.put,recipe=recipe,domain='query',
                context=self.context,initial=self.initial,rows=[],total=1,
                validate=validate,
                seen={canonical(self.initial[0]['configuration'])},
                tokenizer=Tokenizer(),client=Client())
            provenance=batch['items'][0]['provenance']
            if fallback:
                self.assertEqual(provenance['source'],'random_fallback')
                provenance=provenance['query_prompt_policies']['0']
            self.assertEqual(provenance['query_prompt_policy'],
                             'legacy_implicit_v1' if legacy else POLICY_VERSION)
            self.assertEqual(provenance['query_prompt_policy_sha256'],
                             None if legacy else POLICY_SHA256)
            request=evaluate.get(db,'batch_request_0_0')
            if legacy:self.assertEqual(request['messages'],saved['messages'])
            else:self.assertIn('query_plan_rules',json.loads(request['messages'][1]['content']))
            replay=ensure_batch(db,evaluate.get,evaluate.put,recipe=recipe,domain='query',
                context=self.context,initial=self.initial,rows=[],total=1,
                validate=lambda _:self.fail('completed batch revalidated'),seen=set(),
                tokenizer=None,client=None)
            self.assertEqual(batch,replay)
            self.assertEqual(len(calls),0 if legacy else 1)
            db.close()


if __name__ == '__main__':
    unittest.main()
