import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hf_results import capture, upload


class ResultArchiveTests(unittest.TestCase):
    def test_prefixed_dataset_verification_and_no_receipt_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)/'hf'
            stage.mkdir()
            payload = b'archived observations'
            (stage/'results.tar.gz').write_bytes(payload)
            import hashlib
            sha = hashlib.sha256(payload).hexdigest()
            index = dict(capture_completed_at='fixture', roots=[dict(
                archive='results.tar.gz', bytes=len(payload), sha256=sha)])
            (stage/'results-index.json').write_text(json.dumps(index))
            from unittest.mock import MagicMock
            api = MagicMock()
            entry = SimpleNamespace(rfilename='ml-taskset/results.tar.gz',
                size=len(payload), lfs=SimpleNamespace(sha256=sha))
            api.repo_info.return_value = SimpleNamespace(private=True, siblings=[entry])
            api.upload_folder.return_value = SimpleNamespace(oid='a'*40)
            with patch('huggingface_hub.HfApi', return_value=api), patch(
                'huggingface_hub.hf_hub_download', return_value=str(stage/'results-index.json')) as download:
                upload(stage, 'owner/results', 'ml-taskset')
                self.assertEqual(api.upload_folder.call_args.kwargs['path_in_repo'], 'ml-taskset')
                self.assertEqual(download.call_args.args[1], 'ml-taskset/results-index.json')
                receipt = stage.parent/'hf-results-publication.json'
                self.assertTrue(json.loads(receipt.read_text())['verified'])
                receipt.unlink()
                entry.lfs.sha256 = 'bad hash'
                with self.assertRaises(RuntimeError):
                    upload(stage, 'owner/results', 'ml-taskset')
                self.assertFalse(receipt.exists())

    def test_archive_preserves_results_and_wal_but_excludes_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'campaign'
            root.mkdir()
            (root/'result.json').write_text('{"best": 7}')
            (root/'checkpoint.pt').write_bytes(b'not a result')
            (root/'observations.pkl').write_bytes(b'opaque measured result bytes')
            (root/'checkpoint.pkl').write_bytes(b'intermediate trained parameters')
            (root/'api_token.txt').write_text('private token fixture')
            (root/'link.json').symlink_to(root/'result.json')
            with tarfile.open(root/'task.tar.gz', 'w:gz') as archive:
                for name, data in [('checkpoint.pt', b'weights'), ('history.json', b'[1, 2]')]:
                    info = tarfile.TarInfo(name);info.size=len(data)
                    archive.addfile(info, io.BytesIO(data))
            with sqlite3.connect(root/'runtime.sqlite') as conn:
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute('CREATE TABLE results(value INTEGER)')
                conn.execute('INSERT INTO results VALUES(9)')
                conn.commit()
                target = Path(directory)/'capture.tar.gz'
                record = capture(root, target)
            with tarfile.open(target) as archive:
                names = archive.getnames()
                self.assertIn('result.json', names)
                self.assertIn('task.tar.gz.contents/history.json', names)
                self.assertNotIn('checkpoint.pt', names)
                self.assertNotIn('checkpoint.pkl', names)
                self.assertIn('observations.pkl', names)
                self.assertNotIn('api_token.txt', names)
                self.assertNotIn('link.json', names)
                restored = Path(directory)/'restored.sqlite'
                restored.write_bytes(archive.extractfile('runtime.sqlite').read())
                with sqlite3.connect(restored) as conn:
                    self.assertEqual(conn.execute('SELECT * FROM results').fetchall(), [(9,)])
                manifest = json.load(archive.extractfile('capture-manifest.json'))
                self.assertEqual(record['files'], len(manifest['files']))


if __name__ == '__main__':
    unittest.main()
