import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services'))
from released_cpu_handoff import plan_releases


class IncrementalHandoff(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.source = Path(self.temp.name)
        (self.source / 'workers').mkdir()
        (self.source / 'dispatch').mkdir()
        self.settings = {'cpu_pools': {
            'LLMOptimizer4': dict(cpus=list(range(3, 36)), max_new_workers=33),
            'LLMOptimizer2': dict(cpus=list(range(12, 44)), max_new_workers=32)}}

    def tearDown(self):
        self.temp.cleanup()

    def source_workers(self, cpus, finished, prefix='machine4'):
        self.write(f'workers.{prefix}.json', dict(trials=100, workers=[dict(cpus=[c]) for c in cpus]))
        self.write(f'workers/{prefix}.pool.json', dict(state='running', started=0))
        for i, cpu in enumerate(cpus):
            name = f'{prefix}-{i:02d}'
            self.write(f'workers/{name}.json', dict(worker=name, cpus=[cpu],
                state='finished' if i in finished else 'running', events=[]))

    def write(self, name, value):
        (self.source / name).write_text(json.dumps(value))

    def test_partial_pool_releases_one_worker_immediately(self):
        self.source_workers([46, 47, 48], {0})
        p = plan_releases('LLMOptimizer4', self.settings, self.source, [])
        self.assertEqual(p['source_pool_state'], 'running')
        self.assertEqual(len(p['launches']), 1)
        self.assertEqual(p['launches'][0]['cpu'], 46)

    def test_active_preferred_cpu_uses_another_finished_donor(self):
        self.source_workers([46, 47, 64], {2})
        launches = plan_releases('LLMOptimizer4', self.settings, self.source, [])['launches']
        self.assertEqual([x['cpu'] for x in launches], [64])

    def test_restart_does_not_duplicate_donor_or_launch(self):
        self.source_workers([46, 47, 48], {0})
        issued = plan_releases('LLMOptimizer4', self.settings, self.source, [])['launches']
        self.assertEqual(plan_releases('LLMOptimizer4', self.settings, self.source, issued)['launches'], [])
        self.source_workers([46, 47, 48], {0, 2})
        added = plan_releases('LLMOptimizer4', self.settings, self.source, issued)['launches']
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]['index'], 34)
        self.assertEqual(added[0]['cpu'], 48)

    def test_failed_task_evidence_blocks_new_release(self):
        self.source_workers([46], {0})
        self.write('dispatch/problem.failed.json', {})
        with self.assertRaises(RuntimeError):
            plan_releases('LLMOptimizer4', self.settings, self.source, [])
        (self.source / 'dispatch/problem.failed.json').unlink()
        self.write('workers/machine4-00.json', dict(state='finished', worker='machine4-00',
            cpus=[46], events=[dict(returncode=1, evaluated=50)]))
        with self.assertRaises(RuntimeError):
            plan_releases('LLMOptimizer4', self.settings, self.source, [])

    def test_stale_and_incorrect_affinities_are_not_credited(self):
        self.source_workers([46, 47], {0, 1})
        self.write('workers/machine4-00.json', dict(state='finished', worker='machine4-00', cpus=[99]))
        self.write('workers/machine4.pool.json', dict(state='running', started=time.time()+100))
        self.assertEqual(plan_releases('LLMOptimizer4', self.settings, self.source, [])['launches'], [])

    def test_host_limits_and_unique_affinities(self):
        self.source_workers(list(range(46, 76)), set(range(30)))
        launches = plan_releases('LLMOptimizer4', self.settings, self.source, [])['launches']
        self.assertEqual(len(launches), 18)
        self.assertEqual(len({x['cpu'] for x in launches}), 18)
        self.assertEqual(len({x['source_worker'] for x in launches}), 18)
        self.assertTrue(all(x['cpu'] not in range(3, 36) for x in launches))

    def test_host2_capacity_credit_keeps_disjoint_existing_plan(self):
        self.source_workers(list(range(64, 74)), set(range(10)), prefix='machine2')
        launches = plan_releases('LLMOptimizer2', self.settings, self.source, [])['launches']
        self.assertEqual([x['cpu'] for x in launches], list(range(57, 62)))
        self.assertEqual(len({x['source_worker'] for x in launches}), 5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
