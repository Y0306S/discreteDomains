import json
from pathlib import Path
import tempfile
import unittest

from publish_bolt_completion import validate_completed


class CompletionGateTests(unittest.TestCase):
    def campaign(self, root, complete=200, invalid=None):
        tasks = ['task_'+str(i) for i in range(200)]
        (root/'recipe.json').write_text(json.dumps(dict(tasks=tasks)))
        # A stale status file must never satisfy the completion gate.
        (root/'status.json').write_text('{"status":"complete","completed_tasks":200}')
        for task in tasks[:complete]:
            folder = root/'runs'/task
            folder.mkdir(parents=True)
            rows = [dict(runtime=1.0) for _ in range(800)]
            rows[-1]['proposal_source'] = 'random_feasible_fallback'
            result = dict(status='complete', attempts=770, rows=rows,
                          rounds=[{}]*77, identity=dict(task=task))
            if task == invalid:
                result['rows'] = result['rows'][:-1]
            (folder/'complete.json').write_text(json.dumps(result))

    def test_waits_for_every_task_despite_complete_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.campaign(root, complete=199)
            self.assertEqual(validate_completed(root), (199, None))

    def test_completed_budget_and_fallback_counts_are_audited(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.campaign(root)
            count, audit = validate_completed(root)
            self.assertEqual(count, 200)
            self.assertEqual(audit['evaluations'], 160000)
            self.assertEqual(set(audit['random_fallback_proposals'].values()), {1})

    def test_incomplete_result_does_not_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.campaign(root, invalid='task_199')
            with self.assertRaises(ValueError):
                validate_completed(root)


if __name__ == '__main__':
    unittest.main()
