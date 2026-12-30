import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import query_campaign_inputs as inputs


class RestoreTests(unittest.TestCase):
    def test_catalog_fails_for_dependency_omitted_from_both_git_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = '/root/data/recipe.json'
            cfg = dict(pool_path='/root/data/pool.json', pinned_files={
                '/root/data/pool.json': 'pool-hash', '/root/data/helper.py': 'code-hash'})
            recipe = repo / 'snapshot' / path.lstrip('/')
            recipe.parent.mkdir(parents=True)
            recipe.write_text(json.dumps(cfg))
            manifest = dict(files=[dict(path=cfg['pool_path'], sha256='pool-hash')],
                campaigns=dict(cohort=dict(recipe=path, recipe_sha256=inputs.sha(recipe.read_bytes()),
                    inputs=dict(pool_path=cfg['pool_path']), required_pins=cfg['pinned_files'],
                    checkpoint='/root/data/model.ckpt', checkpoint_sha256='checkpoint-hash')))
            with self.assertRaisesRegex(ValueError, 'Unaccounted query dependency'):
                inputs.verify_catalog(manifest, repo)
            (recipe.parent / 'helper.py').write_bytes(b'code')
            # The code exists but differs from the scientific recipe's digest.
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                inputs.verify_catalog(manifest, repo)

    def bundle(self, root, entries=None):
        entries = entries or [('/root/data/first.json', b'{"rows": [1]}'),
                              ('/root/data/second.json', b'{"rows": [2]}')]
        archive = root / 'inputs.tar.gz'
        records = []
        with tarfile.open(archive, 'w:gz') as tf:
            for path, raw in entries:
                member = path.lstrip('/')
                info = tarfile.TarInfo(member)
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))
                records.append(dict(path=path, member=member, bytes=len(raw), sha256=inputs.sha(raw)))
        return archive, dict(files=records, archive=dict(bytes=archive.stat().st_size,
                                                        sha256=inputs.sha(archive.read_bytes())))

    def test_preview_apply_idempotent_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.bundle(root)
            dst = root / 'restore'
            self.assertEqual(inputs.restore(manifest, archive, dst)['missing'], 2)
            self.assertFalse(dst.exists())
            inputs.restore(manifest, archive, dst, apply=True)
            self.assertEqual(inputs.restore(manifest, archive, dst, apply=True)['missing'], 0)
            self.assertEqual((dst / 'root/data/first.json').read_bytes(), b'{"rows": [1]}')

    def test_existing_conflict_prevents_any_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.bundle(root)
            dst = root / 'restore'
            conflict = dst / 'root/data/second.json'
            conflict.parent.mkdir(parents=True)
            conflict.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
                inputs.restore(manifest, archive, dst, apply=True)
            self.assertFalse((dst / 'root/data/first.json').exists())

    def test_corrupt_archive_or_member_prevents_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.bundle(root)
            bad = copy.deepcopy(manifest)
            bad['files'][1]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'Input digest'):
                inputs.restore(bad, archive, root / 'restore', apply=True)
            self.assertFalse((root / 'restore').exists())
            archive.write_bytes(archive.read_bytes() + b'corruption')
            with self.assertRaisesRegex(ValueError, 'Archive digest'):
                inputs.restore(manifest, archive, root / 'restore', apply=True)

    def test_symlink_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive, manifest = self.bundle(root)
            dst = root / 'restore'
            dst.mkdir()
            (dst / 'root').symlink_to(root / 'outside')
            with self.assertRaisesRegex(ValueError, 'Symlink'):
                inputs.restore(manifest, archive, dst, apply=True)
            archive, manifest = self.bundle(root, [('/root/data/../../escape.json', b'{}')])
            with self.assertRaisesRegex(ValueError, 'Unexpected destination'):
                inputs.restore(manifest, archive, root / 'clean', apply=True)

    def test_extra_duplicate_and_link_archive_members_rejected(self):
        for kind in ('extra', 'duplicate', 'symlink'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                archive, manifest = self.bundle(root)
                with tarfile.open(archive, 'r:gz') as tf:
                    old = [(m, tf.extractfile(m).read()) for m in tf]
                with tarfile.open(archive, 'w:gz') as tf:
                    for member, raw in old:
                        tf.addfile(member, io.BytesIO(raw))
                    extra = tarfile.TarInfo('root/data/first.json' if kind != 'extra' else 'unlisted')
                    extra.size = 0
                    if kind == 'symlink':
                        extra.type = tarfile.SYMTYPE
                        extra.linkname = '/tmp/outside'
                    tf.addfile(extra, io.BytesIO())
                manifest['archive'].update(bytes=archive.stat().st_size, sha256=inputs.sha(archive.read_bytes()))
                with self.assertRaisesRegex(ValueError, 'unsafe archive member'):
                    inputs.restore(manifest, archive, root / 'restore', apply=True)
                self.assertFalse((root / 'restore').exists())

    def test_fresh_secrets_are_never_in_bundle(self):
        inputs.clean_json(b'{"token_file":"/root/data/services/token"}')
        for raw in [b'{"token":"private"}', b'{"nested":{"api_key":"private"}}',
                    b'{"value":"hf_' + b'A' * 30 + b'"}']:
            with self.assertRaisesRegex(ValueError, 'Credential'):
                inputs.clean_json(raw)

    def test_pool_validation_rejects_relabelled_or_duplicate_starts(self):
        cfg = dict(original_warm_start_rows=30, additional_warm_evaluations=20,
                   warm_start_rows=50, rounds=75, batch_size=10, total_observations=800,
                   pool_sha256='pool', vae_sha256='vae', tasks=['task'])
        frozen = dict(tasks=dict(task=[dict(plan=[i], runtime=i+1) for i in range(30)]))
        extra = dict(generation_only=True, evaluated=False, sql_evaluations=0,
                     original_warm30_pool_sha256='pool', tasks=dict(task=[dict(
                         plan=[i], evaluated=False, validated=True, cross_join=False,
                         source='trained_warm_start_model') for i in range(30, 50)]))
        services = dict(domain='ceb_query_runtime', expected_checkpoint_sha256='vae',
                        workers=[dict(url='http://127.0.0.1:28300')], token_file='/root/data/token')
        inputs.validate_pools(cfg, frozen, extra, services)
        extra['tasks']['task'][0]['plan'] = [0]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            inputs.validate_pools(cfg, frozen, extra, services)
        extra['tasks']['task'][0]['plan'] = [30]
        extra['evaluated'] = True
        with self.assertRaisesRegex(ValueError, 'unevaluated provenance'):
            inputs.validate_pools(cfg, frozen, extra, services)


if __name__ == '__main__':
    unittest.main()
