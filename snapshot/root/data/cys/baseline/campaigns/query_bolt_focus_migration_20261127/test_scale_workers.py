import copy
import unittest
from common import *
from scale_workers import validate

class ScalePlacementTests(unittest.TestCase):
    def setUp(self):
        self.policies=[load(ROOT/f'scale_{h}.json') for h in ['LLMOptimizer4','LLMOptimizer5']]
    def test_slots_and_tasks_use_shared_lease_namespace(self):
        slots=[]
        for p in self.policies:
            validate(p);slots.extend(s['slot'] for s in p['workers'])
        self.assertEqual(len(set(slots)),14)
        self.assertEqual(set(slots),set(range(30,44)))
    def test_reject_duplicate_database(self):
        p=copy.deepcopy(self.policies[0]);p['workers'][1]['db_port']=p['workers'][0]['db_port']
        with self.assertRaises(RuntimeError):validate(p)
    def test_reject_overlap_with_existing_cpu(self):
        p=copy.deepcopy(self.policies[0]);p['workers'][0]['optimizer_cpu']=0
        with self.assertRaises(RuntimeError):validate(p)
    def test_reject_changed_recipe(self):
        p=copy.deepcopy(self.policies[0]);p['recipe_sha256']='changed'
        with self.assertRaises(RuntimeError):validate(p)
    def test_independent_storage_and_ports(self):
        specs=[s for p in self.policies for s in p['workers']]
        self.assertEqual(len({s['pgdata'] for s in specs}),14)
        self.assertEqual(len({s['temp_tablespace_dir'] for s in specs}),14)
        self.assertEqual(len({s['db_port'] for s in specs}),14)

if __name__=='__main__':unittest.main()
