import io
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest

from hf_results import capture


class ResultArchiveTests(unittest.TestCase):
    def test_archive_preserves_results_and_wal_but_excludes_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'campaign'
            root.mkdir()
            (root/'result.json').write_text('{"best": 7}')
            (root/'checkpoint.pt').write_bytes(b'not a result')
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
