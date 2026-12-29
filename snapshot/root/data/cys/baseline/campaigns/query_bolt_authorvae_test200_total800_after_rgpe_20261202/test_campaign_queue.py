"""Dependency gate checks require no SQL, inference, or campaign mutations."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import campaign_queue as queue


class DependencyGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dep = Path(self.temp.name)
        self.tasks = [f'query_{i:03}' for i in range(200)]
        p = self.dep/'recipe.json'; p.write_text(json.dumps(dict(tasks=self.tasks)))
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        self.cfg = dict(tasks=self.tasks, queue_dependency=dict(root=str(self.dep), recipe_sha256=digest))
        for task in self.tasks:
            p = self.dep/'runs'/task/'complete.json'; p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(status='complete', attempts=751, rows=[{}]*800, rounds=[{}]*76,
                best_runtime=1., identity=dict(task=task, recipe_sha256=digest))))
        (self.dep/'task_pauses').mkdir()

    def test_all_200_valid_records_open_filesystem_only_gate(self):
        with patch.object(queue, 'database', side_effect=AssertionError('SQL must not run')), patch.object(queue, 'health', side_effect=AssertionError('Inference must not run')):
            proof = queue.validate_dependency(self.cfg)
        self.assertEqual(len(proof['completion_sha256']), 200)
        self.assertTrue(proof['passed'])

    def test_199_records_cannot_open_gate(self):
        (self.dep/'runs'/self.tasks[-1]/'complete.json').unlink()
        self.assertEqual(len(queue.dependency_missing(self.cfg)), 1)
        with self.assertRaises(AssertionError):
            queue.validate_dependency(self.cfg)

    def test_wrong_budget_cannot_open_gate(self):
        p = self.dep/'runs'/self.tasks[-1]/'complete.json'
        value = json.loads(p.read_text()); value['attempts'] = 750; p.write_text(json.dumps(value))
        with self.assertRaises(AssertionError):
            queue.validate_dependency(self.cfg)

    def test_changed_dependency_recipe_cannot_open_gate(self):
        (self.dep/'recipe.json').write_text('{}')
        with self.assertRaises(AssertionError):
            queue.validate_dependency(self.cfg)

    def test_paused_dependency_cannot_open_gate(self):
        (self.dep/'task_pauses'/'query_000.json').write_text('{}')
        with self.assertRaises(AssertionError):
            queue.validate_dependency(self.cfg)

    def test_warm50_hold_blocks_launch_even_after_rgpe_completes(self):
        root = self.dep/'new_campaign'
        proof_path = root/'hosts'/'LLMOptimizer4'/'dependency_verified.json'
        proof_path.parent.mkdir(parents=True)
        proof_path.write_text(json.dumps(queue.validate_dependency(self.cfg)))
        with patch.object(queue, 'ROOT', root):
            queue.require_gate(self.cfg, 'LLMOptimizer4')
            (root/'HOLD_FOR_WARM50').touch()
            with self.assertRaisesRegex(AssertionError, 'warm-start'):
                queue.require_gate(self.cfg, 'LLMOptimizer4')


class ScalingAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.policy = dict(initial_workers_per_host=32, minimum_memory_headroom_GiB=20,
            additional_memory_headroom_GiB=24, additional_cpu_limit=54,
            additional_cpu_pressure_limit=.2, additional_io_pressure_limit=.2)

    def test_memory_reserve_blocks_initial_workers(self):
        self.assertFalse(queue.admission_allowed(self.policy, 10, 5, 19.9, 0, 0))

    def test_initial_target_allowed_with_memory(self):
        self.assertTrue(queue.admission_allowed(self.policy, 31, 30, 30, 0, 0))

    def test_extra_workers_require_cpu_headroom(self):
        self.assertFalse(queue.admission_allowed(self.policy, 32, 60, 40, 0, 0))

    def test_extra_workers_require_stronger_memory_reserve(self):
        self.assertFalse(queue.admission_allowed(self.policy, 32, 30, 22, 0, 0))

    def test_extra_workers_block_on_cpu_or_storage_pressure(self):
        self.assertFalse(queue.admission_allowed(self.policy, 32, 30, 40, .3, 0))
        self.assertFalse(queue.admission_allowed(self.policy, 32, 30, 40, 0, .3))

    def test_extra_workers_allowed_when_resources_available(self):
        self.assertTrue(queue.admission_allowed(self.policy, 32, 30, 40, .05, .05))


if __name__ == '__main__':
    unittest.main()
