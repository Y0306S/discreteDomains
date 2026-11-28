"""Exercise journal discovery and a consistent backup of uncheckpointed WAL."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

from backup_sqlite import backup, discover


class JournalBackupTests(unittest.TestCase):
    def test_layouts_and_live_wal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            campaign = root/'campaign'
            paths = [campaign/p for p in ['runs/task/runtime.sqlite',
                     'query/runs/task/observations.sqlite',
                     'method/runs/task/runtime.sqlite']]
            for p in paths:
                p.parent.mkdir(parents=True, exist_ok=True)
                sqlite3.connect(p).close()
            self.assertEqual(discover(campaign), sorted(paths))
            source = paths[0]
            with sqlite3.connect(source) as live:
                live.execute('PRAGMA journal_mode=WAL')
                live.execute('CREATE TABLE observed(value INTEGER)')
                live.execute('INSERT INTO observed VALUES(7)')
                live.commit()
                target = root/'backups/runtime.sqlite'
                record = backup(source, target)
                with sqlite3.connect(target) as restored:
                    self.assertEqual(restored.execute('SELECT * FROM observed').fetchall(), [(7,)])
                self.assertEqual(len(record['sha256']), 64)
                with self.assertRaises(FileExistsError):
                    backup(source, target)
                live.execute('INSERT INTO observed VALUES(8)')
                live.commit()
                with sqlite3.connect(target) as restored:
                    self.assertEqual(restored.execute('SELECT COUNT(*) FROM observed').fetchone(), (1,))


if __name__ == '__main__':
    unittest.main()
