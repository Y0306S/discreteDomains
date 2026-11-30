import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hf_results import capture, upload, upload_view


class ResultArchiveTests(unittest.TestCase):
    def test_large_prefixed_upload_is_resumable_and_verified(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)/'hf';stage.mkdir()
            size = 1024**3
            with (stage/'results.tar.gz').open('wb') as stream:
                stream.truncate(size)
            index = dict(capture_completed_at='fixture', roots=[dict(
                archive='results.tar.gz', bytes=size, sha256='fixture')])
            (stage/'results-index.json').write_text(json.dumps(index))
            (stage/'README.md').write_text('fixture')
            (stage/'checkpoint.pt').write_text('excluded')
            api = MagicMock()
            entry = SimpleNamespace(rfilename='ml-taskset/results.tar.gz',
                size=size, lfs=SimpleNamespace(sha256='fixture'))
            import hashlib
            raw = (stage/'results-index.json').read_bytes()
            index_entry = SimpleNamespace(rfilename='ml-taskset/results-index.json',
                size=len(raw), lfs=None, blob_id=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest())
            api.repo_info.return_value = SimpleNamespace(private=True, siblings=[entry,index_entry], sha='b'*40)
            with patch('huggingface_hub.HfApi', return_value=api), patch(
                'huggingface_hub.hf_hub_download', return_value=str(stage/'results-index.json')), patch(
                'hf_results.digest', return_value='fixture'):
                upload(stage, 'owner/results', 'ml-taskset')
            api.upload_folder.assert_not_called()
            args = api.upload_large_folder.call_args.kwargs
            self.assertGreater(args['num_workers'], 1)
            view = Path(args['folder_path'])
            self.assertTrue((view/'ml-taskset/results.tar.gz').is_symlink())
            self.assertFalse((view/'ml-taskset/checkpoint.pt').exists())
            self.assertEqual(json.loads((stage.parent/'hf-results-publication.json').read_text())['revision'], 'b'*40)
            # Rebuilding the same view preserves existing links for resumption.
            self.assertEqual(upload_view(stage, 'ml-taskset'), view)
            with self.assertRaises(ValueError):
                upload_view(stage, '../escape')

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
            raw = (stage/'results-index.json').read_bytes()
            index_entry = SimpleNamespace(rfilename='ml-taskset/results-index.json',
                size=len(raw), lfs=None, blob_id=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest())
            api.repo_info.return_value = SimpleNamespace(private=True, siblings=[entry,index_entry])
            api.upload_folder.return_value = SimpleNamespace(oid='a'*40)
            with patch('huggingface_hub.HfApi', return_value=api), patch(
                'huggingface_hub.hf_hub_download', return_value=str(stage/'results-index.json')) as download:
                upload(stage, 'owner/results', 'ml-taskset')
                self.assertEqual(api.upload_folder.call_args.kwargs['path_in_repo'], 'ml-taskset')
                download.assert_not_called()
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
