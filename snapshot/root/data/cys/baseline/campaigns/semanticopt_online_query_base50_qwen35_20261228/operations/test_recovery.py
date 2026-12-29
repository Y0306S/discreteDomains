"""Check measurement recovery and batch replay without production SQL calls."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import evaluate
from batch import ensure_batch, parse_batch, accept_candidates
from common import load
from protocol import canonical


class RecoveryTests(unittest.TestCase):
    def test_measured_pending_is_returned_without_another_oracle_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = evaluate.connect(Path(tmp))
            pending = dict(status='selected', number=0,
                           answer=dict(next_configuration=dict(plan=[1,2,3,4,2])))
            calls = []
            def oracle(config):
                calls.append(config)
                return dict(configuration=config, objective=1.25, status='success', censored=False)
            with patch.dict(os.environ, DB_PORT='24800'):
                measured = evaluate.measure_pending(db, pending, oracle)
                persisted = evaluate.get(db, 'pending')
                self.assertEqual(persisted['status'], 'measured')
                self.assertEqual(evaluate.measure_pending(db, persisted, oracle), measured)
            self.assertEqual(len(calls), 1)
            db.close()

    def test_lost_oracle_response_remains_in_flight_without_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = evaluate.connect(Path(tmp))
            pending = dict(status='selected', number=0,
                           answer=dict(next_configuration=dict(plan=[1,2,3,4,2])))
            with self.assertRaises(ConnectionError):
                evaluate.measure_pending(db, pending,
                    lambda _: (_ for _ in ()).throw(ConnectionError('connection lost')))
            self.assertEqual(evaluate.get(db, 'pending')['status'], 'in_flight')
            self.assertEqual(db.execute('select count(*) from records').fetchone()[0], 0)
            db.close()

    def test_duplicate_rejections_and_completed_batch_replay(self):
        recipe = copy.deepcopy(load(ROOT/'recipe.json'))
        recipe['batch_policy']['max_requests'] = 1
        recipe['batch_policy']['size'] = 2
        recipe['query_cache_policy'] = {}
        calls = []
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs): return 'prompt'
            def __call__(self, *args, **kwargs): return dict(input_ids=[1])
        class Client:
            state = {'counter': 1}
            last_response = None
            def complete_messages(self, *args, **kwargs):
                calls.append(1)
                return '{"1":[2],"2":[2],"3":[3]}'
        initial = [dict(configuration=dict(plan=[1]), objective=1., status='success', censored=False)]
        with tempfile.TemporaryDirectory() as tmp:
            db = evaluate.connect(Path(tmp))
            kwargs = dict(recipe=recipe, domain='query', context=dict(task_id='test'),
                initial=initial, rows=[], total=2, validate=lambda _: None,
                seen={canonical(dict(plan=[1]))}, tokenizer=Tokenizer(), client=Client())
            batch = ensure_batch(db, evaluate.get, evaluate.put, **kwargs)
            self.assertEqual([x['answer']['next_configuration'] for x in batch['items']],
                             [dict(plan=[2]), dict(plan=[3])])
            self.assertEqual(ensure_batch(db, evaluate.get, evaluate.put, **kwargs), batch)
            self.assertEqual(len(calls), 1)
            db.close()


if __name__ == '__main__':
    unittest.main()
