"""Exercise the real journal, resolver and fallback without model or oracle calls."""
import contextlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import common
import generate


class GenerationTests(unittest.TestCase):
    def run_fixture(self, domain, mode):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            out = root / 'outputs'
            trained = root / 'training'
            trained.mkdir()
            common.atomic(trained / 'TRAINED.json', dict(epoch=5, base_model=common.BASE,
                model='fixture-model', weights_sha256={}))
            modules = {'torch': types.SimpleNamespace(set_num_threads=Mock(), manual_seed=Mock(),
                cuda=types.SimpleNamespace(manual_seed_all=Mock()))}
            if domain == 'taskset':
                sys.path.insert(0, str(common.OLD / 'code'))
                from ConfigSpace import Configuration
                from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
                space = cs_from_spec(common.read(common.OLD / 'assets/schema.json'))
                space.seed(917)
                task = common.cohort_tasks(domain, 3)[0]
                repeated = json.dumps(dict(space.get_default_configuration()))
                unique = [json.dumps(dict(space.sample_configuration())) for _ in range(10)]
                def validate_item(item):
                    space.check_configuration(Configuration(space, values=item['config']))
                    return generate.configuration_key(item['config'])
                expected = 10
            else:
                task = 'fixture_query'
                def validate(_domain, _task, text):
                    value = json.loads(text)
                    return value, tuple(value['plan'])
                modules.update({
                    'generate_online': types.SimpleNamespace(validate=validate),
                    'online_prompts': types.SimpleNamespace(query_messages=lambda *a: [{}, {}]),
                    'query_data': types.SimpleNamespace(plan_key=lambda plan: tuple(plan),
                        task_description=lambda task: {}, definition=lambda task: ({}, None, None, None)),
                    'random_plans': types.SimpleNamespace(query_proposal=lambda d, c, rng:
                        {'plan':[rng.randrange(1000, 1000000000)]})})
                recipe = root / 'query_template'
                recipe.mkdir()
                common.atomic(root / 'pool.json', dict(tasks={task:[{'plan':[i]} for i in range(30)]}))
                common.atomic(recipe / 'recipe.json', dict(pool_path=str(root / 'pool.json')))
                stack.enter_context(patch.object(generate, 'QUERY_TEMPLATE', recipe))
                repeated = json.dumps({'plan':[30]})
                unique = [json.dumps({'plan':[i]}) for i in range(30, 50)]
                def validate_item(item):
                    return validate('query', task, json.dumps({'plan':item['plan']}))[1]
                expected = 20
            if mode == 'invalid':
                # Empty assignments must not masquerade as model recommendations.
                text = '{}' if domain == 'taskset' else 'invalid-json'
                client = types.SimpleNamespace(complete_messages=Mock(return_value=text), last_generation={})
            elif mode == 'duplicate':
                client = types.SimpleNamespace(complete_messages=Mock(return_value=repeated), last_generation={})
            else:
                client = types.SimpleNamespace(complete_messages=Mock(side_effect=unique), last_generation={})
            modules['hf_qwen_client'] = types.SimpleNamespace(HuggingFaceQwenClient=lambda *a, **k:client)
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.object(generate, 'OPS', root))
            stack.enter_context(patch.object(generate, 'generation', return_value=out))
            stack.enter_context(patch.object(generate, 'stage_root', return_value=trained))
            stack.enter_context(patch.object(generate, 'cohort_tasks', return_value=[task]))
            stack.enter_context(patch.object(sys, 'argv', ['generate.py', '--domain', domain,
                '--cohort', '3', '--worker', '0']))
            generate.main()
            result = common.read(out / (task + '.json'))
            self.assertEqual(len(result['items']), expected)
            keys = [validate_item(item) for item in result['items']]
            self.assertEqual(len(set(keys)), expected)
            if domain == 'query':
                self.assertFalse(set(keys) & {(i,) for i in range(30)})
            count = expected if mode == 'unique' else 200
            self.assertEqual(client.complete_messages.call_count, count)
            self.assertEqual(result['model_attempts'], count)
            self.assertEqual(result['model_attempt_limit'], 200)
            model_items = expected if mode == 'unique' else (1 if mode == 'duplicate' else 0)
            self.assertEqual(result['model_items'], model_items)
            self.assertEqual(result['random_items'], expected - model_items)
            self.assertFalse(any(item['evaluated'] for item in result['items']))
            with sqlite3.connect(out / (task + '.sqlite')) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM samples').fetchone()[0], count)
                self.assertEqual(db.execute('SELECT count(*) FROM samples WHERE resolved IS NULL').fetchone()[0], 0)
            # Simulate interruption after all durable journals, before final publication.
            (out / (task + '.json')).unlink()
            client.complete_messages.side_effect = AssertionError('must reuse committed raw responses')
            generate.main()
            resumed = common.read(out / (task + '.json'))
            self.assertEqual(resumed['items'], result['items'])
            self.assertEqual(client.complete_messages.call_count, count)

    def test_taskset_cap200_unique_random_fill_and_journal_resume(self):
        for mode in ['duplicate', 'invalid', 'unique']:
            with self.subTest(mode=mode):
                self.run_fixture('taskset', mode)

    def test_query_cap200_shared30_exclusion_random_fill_and_journal_resume(self):
        for mode in ['duplicate', 'invalid', 'unique']:
            with self.subTest(mode=mode):
                self.run_fixture('query', mode)


if __name__ == '__main__':
    unittest.main()
