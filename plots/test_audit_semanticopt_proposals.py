import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from audit_semanticopt_proposals import audit_task


class ProposalAuditTests(unittest.TestCase):
    def test_rejections_are_separate_from_evaluated_quality_and_censoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root/'query/runs/task'
            directory.mkdir(parents=True)
            database = directory/'observations.sqlite'
            with sqlite3.connect(database) as db:
                db.executescript('CREATE TABLE records(n INTEGER PRIMARY KEY, value TEXT); '
                                 'CREATE TABLE state(key TEXT PRIMARY KEY, value TEXT);')
                initial = [dict(objective=10, status='success', censored=False)]
                rows = [dict(proposal_source='llm', objective=8, status='success', censored=False),
                        dict(proposal_source='random_fallback', objective=1, status='timeout', censored=True),
                        dict(proposal_source='random_fallback', objective=7, status='success', censored=False)]
                for n, row in enumerate(rows):
                    db.execute('INSERT INTO records VALUES (?, ?)', (n, json.dumps(row)))
                values = dict(initial=initial, batch_build_0=dict(errors=[
                    dict(error='Duplicate configuration'),
                    dict(error='Invalid canonical query configuration: Wrong number of joins'),
                    dict(error='Expected a JSON object')]),
                    batch_request_0_0=dict(settings=dict(max_new_tokens=100),
                                           generation=dict(output_tokens=100)))
                for key, value in values.items():
                    db.execute('INSERT INTO state VALUES (?, ?)', (key, json.dumps(value)))
            before = database.read_bytes()
            result = audit_task(root, 'task', 3)
            self.assertEqual(result['rejection_events'], dict(duplicate_configuration=1,
                invalid_query_plan=1, parse_or_response_schema_error=1))
            self.assertEqual(result['sources'], dict(llm=1, random_fallback=2))
            self.assertEqual(result['final_best_seconds'], 7)
            self.assertEqual(result['outcomes_by_source']['llm']['incumbent_improvements'], 1)
            self.assertEqual(result['outcomes_by_source']['random_fallback']['censored'], 1)
            self.assertEqual(result['requests_hitting_output_limit'], 1)
            self.assertEqual(database.read_bytes(), before)
            with self.assertRaises(ValueError):
                audit_task(root, 'task', 4)


if __name__ == '__main__':
    unittest.main()
