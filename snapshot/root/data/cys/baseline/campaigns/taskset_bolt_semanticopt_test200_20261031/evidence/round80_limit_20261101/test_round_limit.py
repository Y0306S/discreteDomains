import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'services'))
sys.path.insert(0, str(ROOT / 'code'))
from round80_controller import enforce
from campaign_io import TaskStore


class RoundLimit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'task.sqlite'
        self.store = TaskStore(self.path, {'task': 'fixture'})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def rows(self, count):
        with self.store.db:
            self.store.db.executemany('INSERT INTO rounds VALUES (?,?)',
                [(i, json.dumps({'attempt': i})) for i in range(1, count+1)])

    def test_under80_runs_without_pause(self):
        self.rows(79)
        self.assertFalse(enforce(self.path)['reached'])
        self.assertIsNone(self.store.get('paused'))

    def test_at80_sets_control_marker_without_editing_history_or_optimizer(self):
        self.rows(80)
        self.store.put('snapshot', {'optimizer': {'trial_cnt': 80, 'budget': 100}})
        before = self.store.rows()
        result = enforce(self.path)
        self.assertTrue(result['reached'])
        self.assertEqual(self.store.rows(), before)
        self.assertEqual(self.store.get('snapshot')['optimizer']['budget'], 100)
        self.assertEqual(self.store.get('paused')['kind'], 'operator_round_limit')
        self.assertIsNone(self.store.get('completion'))
        marker = self.store.get('round_limit')
        enforce(self.path)
        self.assertEqual(marker, self.store.get('round_limit'))

    def test_owned_evaluation_can_commit_and_pause_survives(self):
        self.rows(80)
        self.store.put('pending', {'config': {'x': 2}})
        self.store.put('evaluation_started', {'attempt': 81})
        self.assertTrue(enforce(self.path)['in_progress'])
        self.assertEqual(self.store.get('pending')['config'], {'x': 2})
        self.store.finish(81, {'attempt': 81, 'status': 'success'}, {'optimizer': {'trial_cnt': 81}})
        self.assertEqual(len(self.store.rows()), 81)
        self.assertEqual(self.store.get('paused')['kind'], 'operator_round_limit')
        self.assertFalse(enforce(self.path)['in_progress'])

    def test_existing_infrastructure_pause_is_preserved(self):
        self.rows(80)
        pause = {'error': 'original evidence', 'at': 1}
        self.store.put('paused', pause)
        self.assertTrue(enforce(self.path)['infrastructure_paused'])
        self.assertEqual(self.store.get('paused'), pause)

    def test_existing100_completion_and_rows_are_untouched(self):
        self.rows(100)
        completion = {'attempts': 100, 'status': 'complete'}
        self.store.put('completion', completion)
        self.assertTrue(enforce(self.path)['complete_original_budget'])
        self.assertEqual(self.store.get('completion'), completion)
        self.assertIsNone(self.store.get('paused'))
        self.assertIsNone(self.store.get('round_limit'))

    def test_plan_and_missing_database_do_not_create_or_pause(self):
        missing = self.path.parent / 'missing.sqlite'
        self.assertFalse(enforce(missing)['reached'])
        self.assertFalse(missing.exists())
        self.rows(80)
        self.assertTrue(enforce(self.path, execute=False)['reached'])
        self.assertIsNone(self.store.get('paused'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
