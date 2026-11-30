import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from upload_supervisor import alive, identity, progress, verified


class SupervisorTests(unittest.TestCase):
    def test_dataset_receipt_must_match_current_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root/'results-index.json'; index.write_text('{"roots": []}')
            receipt = root/'receipt.json'
            job = dict(kind='dataset', stage=str(root), receipt=str(receipt), repo_id='u/r', prefix='p')
            value = dict(verified=True, repo_id='u/r', prefix='p',
                index_sha256=hashlib.sha256(index.read_bytes()).hexdigest())
            receipt.write_text(json.dumps(value)); self.assertTrue(verified(job))
            index.write_text('{"roots": [1]}'); self.assertFalse(verified(job))

    def test_progress_ignores_repeated_reports_and_error_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cache = root/'.cache/huggingface/upload'; cache.mkdir(parents=True)
            meta = cache/'file.metadata'; meta.write_text('0\n10\n0\nsha\nlfs\n\n0\n0\n')
            log = root/'log'; log.write_text('VERIFIED PAYLOAD 50/800 files\n')
            job = dict(stage=str(root))
            before = progress(job, log)
            with log.open('a') as f:
                f.write('Retrying https://private.invalid/?credential=secret\nFiles: unchanged\n')
            self.assertEqual(progress(job, log), before)
            meta.write_text('0\n10\n0\nsha\nlfs\n\n1\n0\n')
            self.assertNotEqual(progress(job, log), before)

    def test_reused_process_id_is_not_considered_owned(self):
        import os
        me = identity(os.getpid()); self.assertTrue(alive(me))
        self.assertFalse(alive(dict(me, start_ticks='0')))


if __name__ == '__main__':
    unittest.main()
