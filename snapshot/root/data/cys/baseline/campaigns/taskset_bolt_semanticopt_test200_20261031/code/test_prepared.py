"""CPU-only contract tests. All LLM replies and TaskSet objectives are synthetic fixtures."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ConfigSpace import Configuration
from campaign_io import InfrastructureError, TaskStore, canonical
from mindware.components.optimizers.strict_recommendation import StrictRecommendationResolver
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
from run_taskset_semanticopt import ROOT, context_for, run_bounded, settle_task
from semanticopt_taskset_optimizer import SemanticOptOptimizer, initialization_payload, weighted_ei
from qwen_inference_transport import SharedInferenceError


class FakeClient:
    def __init__(self, replies):
        self.replies, self.counter, self.messages = replies, 0, []
        self.last_generation = {}

    def complete_messages(self, messages, use_s1b_template):
        assert use_s1b_template is False
        self.messages.append(copy.deepcopy(messages))
        reply = self.replies[self.counter]
        self.counter += 1
        return reply if isinstance(reply, str) else canonical(reply)

    def inference_state(self):
        return {'counter': self.counter}

    def restore_inference_state(self, state):
        self.counter = state['counter']


class ExtractorFixture:
    calls = 0


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = json.loads((ROOT / 'settings.json').read_text())
        cls.space = cs_from_spec(json.loads((ROOT / 'assets/schema.json').read_text()))
        cls.default = dict(cls.space.get_default_configuration())
        cls.task = json.loads((ROOT / 'assets/tasks.json').read_text())[0]['task_id']

    def optimizer(self, replies):
        client = FakeClient(replies)
        resolver = StrictRecommendationResolver(self.space, default_on_error=True)
        optimizer = SemanticOptOptimizer(self.space, client, resolver,
            context_for(ROOT, self.task, self.space, self.settings), lambda row: optimizer._decisions.append(row))
        optimizer._decisions = []
        return optimizer, client

    def five(self):
        return {'initial_configuration_' + str(i): self.default for i in range(1, 6)}

    def prior(self, optimizer):
        optimizer.semantic_history = [dict(configuration=self.default, proposal={}, status='success', objective=0.8)
                                      for _ in range(5)]
        optimizer.trial_cnt = 5

    def test_initial_prose_and_taskset_prompt(self):
        optimizer, client = self.optimizer(['Some suggestions:\n' + canonical(self.five()) + '\nEnd.'])
        proposal = optimizer._suggest()
        self.assertEqual(proposal['config'], self.default)
        self.assertEqual(len(optimizer.semantic_initial), 5)
        self.assertIn('TaskSet', client.messages[0][0]['content'])
        context = json.loads(client.messages[0][1]['content'].split('\n')[0])
        self.assertIn('task_profile', context)
        self.assertEqual(context['objective']['direction'], 'minimize')
        self.assertNotIn('algorithm', {hp['name'] for hp in context['ConfigSpace']['hyperparameters']})

    def test_ambiguous_initial_envelopes_rejected(self):
        with self.assertRaises(ValueError):
            initialization_payload(canonical(self.five()) + canonical(self.five()))

    def test_invalid_and_missing_values_use_defaults(self):
        resolver = StrictRecommendationResolver(self.space, default_on_error=True)
        bad = dict(self.default)
        name = next(key for key in bad if key != 'optimizer_family')
        bad[name] = -999
        repaired = dict(resolver.resolve(canonical(bad)))
        self.assertEqual(repaired[name], self.space.get_hyperparameter(name).default_value)
        partial = {'optimizer_family': 'nadamw_grid'}
        config = resolver.resolve(canonical(partial))
        self.space.check_configuration(config)
        self.assertIs(dict(config)['nadamw_grid:use_nesterov'], False)
        with self.assertRaises(ValueError):
            Configuration(self.space, values={'optimizer_family': 'nadamw_grid',
                **{k: v for k, v in dict(config).items() if k != 'optimizer_family'},
                'nadamw_grid:use_nesterov': True})

    def test_default_does_not_override_usable_candidate(self):
        candidate = dict(self.default)
        name = next(key for key in candidate if key != 'optimizer_family')
        hp = self.space.get_hyperparameter(name)
        candidate[name] = float(hp.lower)
        optimizer, client = self.optimizer([
            dict(next_configuration=candidate, mean=0.1, std=0.0),
            dict(next_configuration=self.default, mean=0.5), {},
            dict(next_configuration=self.default, mean=0.9, std=0.0)])
        self.prior(optimizer)
        selected = optimizer._suggest()
        self.assertEqual(selected['config'], candidate)
        self.assertEqual(client.counter, 4)

    def test_default_forecast_competes_by_ei(self):
        optimizer, client = self.optimizer([
            dict(next_configuration=self.default, mean=0.7, std=0.0),
            dict(next_configuration=self.default), {},
            dict(next_configuration=self.default, mean=0.1, std=0.0)])
        self.prior(optimizer)
        selected = optimizer._suggest()
        self.assertIn('labelled default', selected['note'])
        self.assertAlmostEqual(selected['acquisition'], 0.7)

    def test_both_missing_use_one_shared_default_forecast(self):
        optimizer, client = self.optimizer([{}, {}, {}, {}, {}])
        self.prior(optimizer)
        proposal = optimizer._suggest()
        self.assertEqual(proposal['config'], self.default)
        self.assertIsNone(proposal['prediction'])
        self.assertEqual(client.counter, 5)

    def test_failure_probability_and_zero_std(self):
        self.assertAlmostEqual(weighted_ei(0.2, 0.0, 0.5, 0.8), 0.3)
        self.assertEqual(weighted_ei(0.9, 0.0, 0.0, 0.8), 0)
        optimizer, _ = self.optimizer([])
        with self.assertRaises(ValueError):
            optimizer._stats({'mean': 0.2, 'std': 0.1}, True)

    def test_budget_failure_timeout_and_completed_resume(self):
        optimizer, client = self.optimizer([self.five()])
        calls = []

        def evaluate(config, store):
            index = len(calls)
            calls.append(config)
            if index == 1:
                return dict(status='timeout', elapsed_seconds=2400)
            if index == 2:
                return dict(status='failure', error='numerical divergence')
            return dict(status='success', objective=0.4 - index * 0.01, perf=-0.4 + index * 0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task.sqlite'
            store = TaskStore(path, {'test': 1})
            settle_task(store, optimizer, client, ExtractorFixture(), evaluate, 5)
            rows = store.rows()
            self.assertEqual(len(rows), 5)
            self.assertTrue(rows[1]['timeout'])
            self.assertIsNone(rows[1]['perf'])
            self.assertNotIn('objective', optimizer.semantic_history[1])
            self.assertEqual(rows[2]['best_perf'], rows[1]['best_perf'])
            store.close()
            store = TaskStore(path, {'test': 1})
            fresh, replay_client = self.optimizer([self.five()])
            settle_task(store, fresh, replay_client, ExtractorFixture(), evaluate, 5)
            self.assertEqual(len(calls), 5)
            self.assertEqual(fresh.trial_cnt, 5)
            store.close()
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()),
                             ['task.sqlite', 'task.sqlite.lock'])

    def pending_store(self, directory):
        store = TaskStore(Path(directory) / 'task.sqlite', {'test': 1})
        optimizer, client = self.optimizer([self.five()])
        proposal = optimizer._suggest()
        store.put('pending', dict(proposal=proposal, decisions=[], optimizer=optimizer.state(),
            inference=client.inference_state(), extractor_calls=0))
        store.put('evaluation_started', {'attempt': 1})
        return store, optimizer, client

    def test_saved_measured_result_resumed_without_reevaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            store, optimizer, client = self.pending_store(directory)
            store.put('evaluation_result', dict(status='success', objective=0.3, perf=-0.3))
            settle_task(store, optimizer, client, ExtractorFixture(), lambda *_: self.fail('reevaluated'), 1)
            self.assertEqual(optimizer.trial_cnt, 1)
            store.close()

    def test_unknown_result_is_not_reevaluated(self):
        with tempfile.TemporaryDirectory() as directory:
            store, optimizer, client = self.pending_store(directory)
            with self.assertRaises(InfrastructureError):
                settle_task(store, optimizer, client, ExtractorFixture(), lambda *_: self.fail('reevaluated'), 1)
            self.assertEqual(store.rows(), [])
            store.close()

    def test_exclusive_ownership_and_recipe_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task.sqlite'
            store = TaskStore(path, {'test': 1})
            with self.assertRaises(BlockingIOError):
                TaskStore(path, {'test': 1})
            store.close()
            with self.assertRaises(InfrastructureError):
                TaskStore(path, {'test': 2})

    def test_worker_yield_preserves_budget_and_resumes_once(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskStore(Path(directory) / 'task.sqlite', {'test': 1})
            optimizer, client = self.optimizer([self.five()])
            calls = []
            def evaluate(config, _):
                calls.append(config)
                return dict(status='success', objective=.4, perf=-.4)
            settle_task(store, optimizer, client, ExtractorFixture(), evaluate, 5, stop_after=1)
            self.assertEqual(len(calls), 1)
            self.assertIsNone(store.get('completion'))
            fresh, replay = self.optimizer([self.five()])
            settle_task(store, fresh, replay, ExtractorFixture(), evaluate, 5)
            self.assertEqual(len(calls), 5)
            self.assertEqual(replay.counter, 1)
            self.assertEqual(store.get('completion')['attempts'], 5)
            store.close()

    def test_inference_outage_does_not_consume_an_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskStore(Path(directory) / 'task.sqlite', {'test': 1})
            optimizer, client = self.optimizer([])
            def outage(*args, **kwargs):
                raise SharedInferenceError('pool unavailable')
            client.complete_messages = outage
            with self.assertRaises(SharedInferenceError):
                settle_task(store, optimizer, client, ExtractorFixture(), lambda *_: self.fail('evaluated'), 1)
            self.assertEqual(optimizer.trial_cnt, 0)
            self.assertEqual(store.rows(), [])
            store.close()

    def test_missing_evaluator_result_is_infrastructure_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskStore(Path(directory) / 'task.sqlite', {'test': 1})
            result = run_bounded([sys.executable, '-c', 'pass'], {'scratch_root': directory}, 3, store)
            self.assertEqual(result['status'], 'infrastructure_error')
            self.assertEqual(store.rows(), [])
            store.close()

    def test_whole_timeout_kills_subprocess_descendants(self):
        with tempfile.TemporaryDirectory() as directory:
            store = TaskStore(Path(directory) / 'task.sqlite', {'test': 1})
            pidfile = Path(directory) / 'child.pid'
            source = ('import subprocess,sys,time; from pathlib import Path; '
                      'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(15)"]); '
                      'Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(15)')
            result = run_bounded([sys.executable, '-c', source, str(pidfile)],
                {'scratch_root': directory}, 0.5, store)
            self.assertEqual(result['status'], 'timeout')
            self.assertLess(result['elapsed_seconds'], 3)
            if pidfile.exists():
                pid = int(pidfile.read_text())
                status = Path('/proc') / str(pid) / 'stat'
                if status.exists():
                    self.assertIn(status.read_text().split()[2], ('Z', 'X'))
            store.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
