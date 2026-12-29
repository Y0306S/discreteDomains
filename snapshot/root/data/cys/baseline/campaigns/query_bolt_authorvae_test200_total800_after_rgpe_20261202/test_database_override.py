import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import unittest
import campaign_queue as q

class DatabaseOverrideTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.file=self.root/'operations/io_repair_20261203/database_overrides.json';self.file.parent.mkdir(parents=True)
        self.spec=dict(host='Controller',slot=100,db_port=21300,pgdata='/old',temp_tablespace_dir='/old/temp')
    def test_only_replacement_slot_paths_change(self):
        self.file.write_text(json.dumps({'Controller:100':{'pgdata':'/dev/shm/new','temp_tablespace_dir':'/dev/shm/newtemp'}}))
        with patch.object(q,'ROOT',self.root):
            actual=q.effective_database_spec(self.spec)
            other=dict(self.spec,slot=101)
            self.assertEqual(q.effective_database_spec(other),other)
        self.assertEqual(actual['pgdata'],'/dev/shm/new')
        self.assertEqual(actual['db_port'],21300)
        self.assertEqual(self.spec['pgdata'],'/old')
    def test_override_cannot_change_method_or_budget(self):
        self.file.write_text(json.dumps({'Controller:100':{'method':'other'}}))
        with patch.object(q,'ROOT',self.root),self.assertRaises(AssertionError):q.effective_database_spec(self.spec)

if __name__=='__main__':unittest.main()
