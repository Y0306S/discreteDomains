import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from audit_publication import audit


class PublicationAuditTests(unittest.TestCase):
    def test_final_audit_requires_exact_remote_index_and_archive_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(name, value):
                p = root/name; p.write_text(json.dumps(value)); return str(p)
            index = dict(roots=[dict(archive='results.tar.gz', bytes=99, sha256='expected')])
            index_path = save('results-index.json', index)
            job = dict(id='results', receipt=save('receipt.json', dict(verified=True,
                repo_id='user/results', prefix='p', revision='a'*40)), stage=str(root),
                prefix='p', repo_id='user/results')
            config = dict(inventory=save('inventory.json', dict(models=[])),
                models_receipt=save('models.json', []), datasets=[job])
            api = MagicMock()
            remote = SimpleNamespace(rfilename='p/results.tar.gz', size=99,
                lfs=SimpleNamespace(sha256='expected'))
            raw = Path(index_path).read_bytes()
            index_entry = SimpleNamespace(rfilename='p/results-index.json', size=len(raw),
                lfs=None, blob_id=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest())
            info = SimpleNamespace(private=True, siblings=[remote,index_entry])
            api.repo_info.return_value = info
            with patch('huggingface_hub.HfApi', return_value=api), patch(
                    'huggingface_hub.hf_hub_download', return_value=index_path):
                self.assertTrue(audit(config)['verified'])
                api.repo_info.assert_called_with('user/results', repo_type='dataset',
                    revision='a'*40, files_metadata=True)
                remote.lfs.sha256 = 'wrong'
                with self.assertRaises(RuntimeError):
                    audit(config)
                remote.lfs.sha256 = 'expected'; info.private = False
                with self.assertRaises(RuntimeError):
                    audit(config)
                info.private = True
                index_entry.blob_id = 'wrong'
                with self.assertRaises(RuntimeError):
                    audit(config)


if __name__ == '__main__':
    unittest.main()
