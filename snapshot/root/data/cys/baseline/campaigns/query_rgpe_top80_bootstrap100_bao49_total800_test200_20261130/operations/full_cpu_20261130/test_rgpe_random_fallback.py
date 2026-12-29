"""Validate native plan constraints, budget boundaries, and resume without SQL."""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

OP = Path(__file__).resolve().parent
ROOT = OP.parents[1]
sys.path[:0] = [str(ROOT), str(OP)]
import runner
import rgpe_random_fallback as fallback


class FakeVAE:
    def encode(self, plans):
        return [[0.] * 64 for _ in plans]


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / 'recipe.json').read_text())
        self.pool = json.loads(Path(self.cfg['pool_path']).read_text())['tasks']
        self.previous_root = runner.ROOT
        self.folder = tempfile.TemporaryDirectory()
        runner.ROOT = Path(self.folder.name)
        (runner.ROOT / 'recipe.json').write_bytes((ROOT / 'recipe.json').read_bytes())

    def tearDown(self):
        runner.ROOT = self.previous_root
        self.folder.cleanup()

    def state(self, task):
        state = dict(rows=copy.deepcopy(self.pool[task]), turbo=dict(length=.8))
        (runner.ROOT / 'runs' / task).mkdir(parents=True, exist_ok=True)
        return state

    def test_native_random_valid_unique_for_all_200_queries(self):
        for task in self.cfg['tasks']:
            seen = {runner.plan_key(row['plan']) for row in self.pool[task]}
            rng = random.Random(17)
            for _ in range(10):
                plan = fallback.draw_random(runner, task, seen, rng)
                self.assertNotIn(runner.plan_key(plan), seen)
                seen.add(runner.plan_key(plan))

    def test_partial_batch_preserved_and_resume_identical(self):
        task = 'CEB_10A65'; state = self.state(task)
        seen = {runner.plan_key(row['plan']) for row in state['rows']}
        plan = fallback.draw_random(runner, task, seen, random.Random(19))
        retained = dict(plan=plan, proposed_z=[1.] * 64, proposal_source='rgpe_top80_bootstrap100')
        before = copy.deepcopy(state)
        batch = fallback.fill(runner, task, state, FakeVAE(), 74, self.cfg,
                              [retained], [], dict(target_observations=2), [])
        self.assertEqual(len(batch['items']), 10)
        self.assertEqual(batch['items'][0], retained)
        self.assertEqual(batch['fit']['random_fallback_count'], 9)
        self.assertEqual(state, before)
        self.assertEqual(batch, fallback.resume(runner, task, state, FakeVAE(), 74, self.cfg))
        row = fallback.annotate_observation(runner, task, dict(plan=batch['items'][1]['plan']))
        self.assertEqual(row['source_phase'], 'random_valid_fallback')
        self.assertNotIn('source_phase', fallback.annotate_observation(runner, task, dict(plan=plan)))

    def test_final_round_only_fills_one(self):
        task = 'CEB_11A6'; state = self.state(task)
        state['rows'] = (state['rows'] * 17)[:799]
        batch = fallback.fill(runner, task, state, FakeVAE(), 76, self.cfg, [], [], {}, [])
        self.assertEqual(len(batch['items']), 1)
        self.assertEqual(batch['fit']['random_fallback_count'], 1)

    def test_exhaustion_does_not_return_invalid_or_duplicate_plans(self):
        task = 'CEB_11A6'; state = self.state(task)
        amended = dict(fallback.policy(), max_random_draws=3)
        with patch.object(fallback, 'policy', return_value=amended), patch.object(
                fallback, 'draw_random', side_effect=ValueError('duplicate')):
            with self.assertRaises(RuntimeError):
                fallback.fill(runner, task, state, FakeVAE(), 65, self.cfg, [], [], {}, [])
        self.assertEqual(len(state['rows']), 49)

    def test_invalid_encoding_can_resume_without_redrawing_plans(self):
        task = 'CEB_11A6'; state = self.state(task)
        class BadVAE:
            def encode(self, plans):
                return [[float('nan')] * 64 for _ in plans]
        with self.assertRaises(ValueError):
            fallback.fill(runner, task, state, BadVAE(), 65, self.cfg, [], [], {}, [])
        with patch.object(fallback, 'draw_random', side_effect=AssertionError('must not redraw')):
            batch = fallback.resume(runner, task, state, FakeVAE(), 65, self.cfg)
        self.assertEqual(len(batch['items']), 10)

    def test_random_generation_repeatable(self):
        self.assertEqual(fallback.draw_random(runner, 'CEB_10A65', set(), random.Random(12)),
                         fallback.draw_random(runner, 'CEB_10A65', set(), random.Random(12)))


if __name__ == '__main__':
    unittest.main()
