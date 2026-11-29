import concurrent.futures
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from hf_models import upload, verify_payload


class ModelConcurrencyTests(unittest.TestCase):
    def test_parallel_hash_verification_rejects_corrupt_payload(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'weights').write_bytes(b'exact weights')
            manifest = dict(files=[dict(name='weights', bytes=13,
                sha256=hashlib.sha256(b'exact weights').hexdigest())])
            with patch.dict('os.environ', DISCRETE_HF_VERIFY_WORKERS='4'):
                verify_payload(root, manifest)
                (root/'weights').write_bytes(b'wrong weights')
                with self.assertRaises(RuntimeError):
                    verify_payload(root, manifest)

    def test_concurrent_uploads_of_same_bundle_run_once(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'bundle';folder.mkdir()
            (folder/'payload-manifest.json').write_text(json.dumps(dict(model=dict(id='fixture'))))
            receipts = Path(directory)/'receipts.json'
            calls = []

            def publish(*args):
                calls.append(1)
                time.sleep(0.05)
                receipts.write_text(json.dumps([dict(id='fixture', verified=True,
                    repo_id='owner/discrete-domains-fixture')]))

            with patch('hf_models.upload_locked', side_effect=publish):
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda _:upload(folder, 'owner', receipts), range(4)))
            self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
