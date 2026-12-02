"""CPU regressions: exact plan identity, bounded inference and durable feedback."""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_fsbo_policy import Settings, diversify_center, feedback, new_region, prepare_region, search


def key(plan):
    return tuple(plan)


def row(plan=0, runtime=100., censored=False):
    return dict(plan=[plan], runtime=runtime, censored=censored)


def measured(plan, runtime=100., arm='fsbo', status='completed'):
    return dict(actual_arm=arm, status=status,
                row=row(plan, runtime, status != 'completed'))


def records(plans, fallback=False):
    return [dict(plan=[p], fallback=fallback, decode_retries=51 if fallback else 0)
            for p in plans]


class PolicyTests(unittest.TestCase):
    def test_settings_reject_nonfinite_and_unbounded_work(self):
        for values in [dict(initial_length=float('nan')), dict(pool_size=0),
                       dict(max_probes=4), dict(pool_size=True), dict(min_length=2)]:
            with self.assertRaises(ValueError):
                Settings(**values)
        self.assertIsNone(Settings.from_recipe({}))
        with self.assertRaises(ValueError):
            Settings.from_recipe(dict(adaptive_fsbo=dict(enabled='yes')))

    def test_shrink_uses_fifty_actual_fsbo_outcomes_and_ignores_resource_errors(self):
        cfg = Settings()
        history = [row()]
        region = new_region(cfg)
        for number in range(4, 14):
            items = [measured(number*10+i, 50, status='timeout') for i in range(5)]
            items += [measured(number*10+9, arm='random')]
            items += [measured(999, status='query_resource_error')]
            region = feedback(region, history, items, number, cfg, key)
            history.extend(i['row'] for i in items)
        self.assertEqual(region['nomination'], 'shrink')
        self.assertEqual(region['failures'], 5)
        self.assertEqual(region['length'], .8)  # Probe is required before adoption.
        self.assertEqual(feedback(region, history, [], 13, cfg, key), region)

    def test_three_success_blocks_and_fsbo_center_moves_keep_streak(self):
        cfg = Settings()
        region, history = new_region(cfg), [row()]
        for number, runtime in zip(range(4, 7), (98., 96., 94.)):
            items = [measured(number*10+i, runtime) for i in range(10)]
            region = feedback(region, history, items, number, cfg, key)
            history.extend(i['row'] for i in items)
        self.assertEqual(region['nomination'], 'expand')
        self.assertEqual(region['successes'], 3)

    def test_llm_improvement_resets_partial_feedback_without_success_credit(self):
        cfg = Settings()
        history = [row()]
        region = feedback(new_region(cfg), history,
                          [measured(i, 110) for i in range(5)], 4, cfg, key)
        self.assertEqual(region['block_count'], 5)
        region = feedback(region, history, [measured(20, 50, 'llm')], 5, cfg, key)
        self.assertEqual(region['block_count'], 0)
        self.assertEqual(region['successes'], 0)
        self.assertEqual(region['center_key'], (20,))

    def test_canonical_dedup_union_and_rank_alignment(self):
        cfg = Settings(pool_size=8)
        region = new_region(cfg)
        calls, ranked = [], []

        def decode(length):
            calls.append(length)
            if length == .8:
                return records([0, 1, 1, 2])+records([0]*4, fallback=True)
            return records([3, 4, 5, 6, 7, 8, 9, 10])

        def rank(plans, count):
            ranked.extend(plans)
            return list(range(len(plans)-1, len(plans)-1-count, -1))

        out = search(region, 2, cfg, {(0,)}, decode, lambda p: p, key, rank)
        self.assertLessEqual(len(calls), 3)
        self.assertEqual(len({key(p) for p in ranked}), len(ranked))
        self.assertNotIn([0], ranked)
        self.assertEqual(out['plans'], ranked[-1:-3:-1])
        self.assertLessEqual(out['diagnostics']['raw_samples'], cfg.pool_size*3*52)
        self.assertEqual(region['length'], .8)  # Search doesn't mutate durable input.

    def test_runtime_contraction_does_not_require_greater_novelty(self):
        cfg = Settings(pool_size=8)
        region = dict(new_region(cfg), nomination='shrink')
        out = search(region, 2, cfg, set(),
            lambda length: records(range(8)) if length == .8 else records([20, 21]*4),
            lambda p: p, key, lambda p, n: list(range(n)))
        self.assertEqual(out['diagnostics']['region_after']['length'], .4)
        self.assertEqual(out['diagnostics']['decision']['reason'], 'runtime_shrink')
        self.assertEqual(out['diagnostics']['region_after']['cooldown'], 10)

    def test_no_unbounded_shrinking_or_invalid_batch_padding(self):
        cfg = Settings(pool_size=8)
        region = dict(new_region(cfg), length=.1, nomination='shrink')
        lengths = []

        def decode(length):
            lengths.append(length)
            return records([0]*8, fallback=True)

        out = search(region, 2, cfg, set(), decode, lambda p: p, key,
                     lambda *_: self.fail('No feasible plans to rank'))
        self.assertGreaterEqual(min(lengths), .1)
        self.assertEqual(out['plans'], [])
        self.assertEqual(out['diagnostics']['shortfall'], 2)
        self.assertEqual(out['diagnostics']['region_after']['length'], .1)

    def test_decode_and_posterior_misalignment_fail_closed(self):
        cfg = Settings(pool_size=4)
        for decode, rank in [(lambda _: records([1]), lambda p,n:[0]),
                             (lambda _: records([1,2,3,4]), lambda p,n:[0,0])]:
            with self.assertRaises(ValueError):
                search(new_region(cfg), 2, cfg, set(), decode, lambda p:p, key, rank)

    def test_high_validity_without_duplicates_does_not_force_expansion(self):
        cfg = Settings(pool_size=8)
        calls = []

        def decode(length):
            calls.append(length)
            return records(range(8))

        out = search(new_region(cfg), 2, cfg, set(), decode, lambda p:p, key,
                     lambda p,n:list(range(n)))
        self.assertEqual(calls, [.8])
        self.assertEqual(out['diagnostics']['decision']['reason'], 'hold')

    def test_radius_novelty_is_deduplicated_within_pool_but_not_across_probes(self):
        cfg = Settings(pool_size=8)
        # Same canonical plan can be discovered at two radii. It counts toward
        # each radius's yield but only once in the ranked acquisition union.
        def decode(length):
            return records([1]*8) if length == .8 else records(range(1,9))

        out = search(new_region(cfg), 2, cfg, set(), decode, lambda p:p, key,
                     lambda p,n:list(range(n)))
        diagnostic = out['diagnostics']
        self.assertEqual([p['unique'] for p in diagnostic['probes']], [1,8,8])
        self.assertEqual(diagnostic['unique_union'], 8)

    def test_cooldown_consumes_ten_fsbo_evaluations_without_counting_failures(self):
        cfg = Settings()
        region = dict(new_region(cfg), cooldown=10)
        region = feedback(region, [row()], [measured(i,110) for i in range(10)],
                          4, cfg, key)
        self.assertEqual(region['cooldown'], 0)
        self.assertEqual(region['failures'], 0)
        region = feedback(region, [row()], [measured(i,110) for i in range(10)],
                          5, cfg, key)
        self.assertEqual(region['failures'], 1)

    def test_alternative_measured_center_survives_resume_until_incumbent_improves(self):
        cfg = Settings()
        history = [row(0,10), row(1,12), row(2,13), row(3,14)]
        region = prepare_region(new_region(cfg), history, cfg, key)
        self.assertTrue(diversify_center(region, history, key))
        self.assertEqual(region['center_key'], (1,))
        region = prepare_region(region, history, cfg, key)
        self.assertEqual(region['center_key'], (1,))
        region = feedback(region, history, [measured(4,9,'llm')], 4, cfg, key)
        self.assertEqual(region['center_key'], (4,))
        self.assertIsNone(region['center_override'])


class BackendTests(unittest.TestCase):
    def test_canonical_features_rank_retained_plans_without_second_decode(self):
        from adaptive_fsbo_backend import propose
        encoded, sampled, decodes = [], [], []

        class VAE:
            def encode(self, plans):
                encoded.extend(plans)
                return np.asarray([[float(p[0])]*64 for p in plans])

            def decode(self, points, seed):
                decodes.append((points, seed))
                return records([1, 2, 2, 3])

        class Model:
            def request(self, op, **values):
                if op == 'fit':
                    return {'ok': True}
                sampled.append(values['candidates'])
                return dict(draws=[[0., 10., 1.], [9., 8., 1.]], info={})

        cfg = Settings(pool_size=4, max_probes=1)
        backend = types.SimpleNamespace(adaptive_settings=cfg, adaptive_region=new_region(cfg),
            encodings={}, vae=VAE(), model=Model(), crossjoin=lambda _:False, task='test',
            cfg=dict(vae_sha256='vae', fsbo_weights_sha256='fsbo'),
            q=types.SimpleNamespace(normalized=lambda x,c:x))
        with patch('adaptive_fsbo_backend.canonicalize', side_effect=lambda t,p,**kw:p), \
             patch('adaptive_fsbo_backend.plan_key', side_effect=key):
            out = propose(backend, [row()], 123, 2, [])
        self.assertEqual(out['plans'], [[2], [1]])
        np.testing.assert_array_equal(sampled[0][:,0], [1,2,3])
        self.assertEqual(len(decodes), 1)
        self.assertEqual(encoded, [[0], [1], [2], [3]])


class JournalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_batch
        cls.batch = test_batch
        test_batch.BatchTests.setUpClass()

    def test_pause_replay_commits_proposal_region_and_feedback_once(self):
        import method
        from single_method import Journal, selector
        batch = self.batch
        rows = copy.deepcopy(batch.BatchTests.rows)
        cfg = dict(batch.CFG, adaptive_fsbo=dict(enabled=True))
        settings = Settings.from_recipe(cfg)

        class Backend:
            adaptive_settings = settings
            calls = 0

            def __call__(self, *args):
                self.calls += 1
                after = dict(self.adaptive_region, length=.4, cooldown=0)
                return dict(plans=batch.BatchTests.plans[30:40], diagnostics=dict(
                    policy='adaptive_query_fsbo_v1', region_after=after))

        fsbo = Backend()
        measured_plans, paused = [], [False]

        def evaluate(plan):
            measured_plans.append(plan)
            if len(measured_plans) == 3:
                paused[0] = True
            return batch.measurement(100)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'run.sqlite'
            journal = Journal(path, {'test': True})
            # Reach an FSBO-selected round without issuing LLM requests.
            initial = dict(rows=rows, events=[dict(selected_arm='llm')]*5,
                           selector=selector(), adaptive_settings=settings.identity(),
                           adaptive_region=new_region(settings))
            journal.put('optimization_state', initial)
            with patch('method.select_arm', return_value=('fsbo', {})):
                with self.assertRaises(method.SafePause):
                    method.optimize(journal,batch.TASK,cfg,batch.POLICY,rows,None,
                        evaluate,fsbo,stop_after=6,paused=lambda:paused[0])
            self.assertEqual(journal.get('optimization_state')['adaptive_region']['length'], .8)
            journal.close()
            journal = Journal(path, {'test': True})
            fsbo = Backend()  # Simulate process loss, not only a Python pause.
            paused[0] = False
            with patch('method.select_arm', return_value=('fsbo', {})):
                result = method.optimize(journal,batch.TASK,cfg,batch.POLICY,rows,None,
                    evaluate,fsbo,stop_after=6)
            self.assertEqual(fsbo.calls, 0)  # Frozen proposal was replayed.
            self.assertEqual(len(measured_plans), 10)
            self.assertEqual(len({tuple(p) for p in measured_plans}), 10)
            self.assertEqual(result['adaptive_region']['length'], .4)
            self.assertEqual(result['adaptive_region']['failures'], 1)
            self.assertEqual(result['adaptive_region']['last_committed_round'], 9)
            with self.assertRaisesRegex(ValueError, 'code/settings changed'):
                with patch('method.hashlib.sha256') as digest:
                    digest.return_value.hexdigest.return_value = 'different'
                    method.optimize(journal,batch.TASK,cfg,batch.POLICY,rows,None,
                        evaluate,fsbo,stop_after=6)
            with self.assertRaises(ValueError):
                method.optimize(journal,batch.TASK,batch.CFG,batch.POLICY,rows,None,
                    evaluate,fsbo,stop_after=6)
            journal.close()

    def test_existing_historical_journal_cannot_silently_enable_adaptation(self):
        import method
        from single_method import Journal, selector
        batch = self.batch
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory)/'run.sqlite', {'test': True})
            rows = copy.deepcopy(batch.BatchTests.rows)
            journal.put('optimization_state', dict(rows=rows, events=[{}], selector=selector()))
            with self.assertRaisesRegex(ValueError, 'fresh campaign'):
                method.optimize(journal,batch.TASK,dict(batch.CFG,adaptive_fsbo=dict(enabled=True)),
                    batch.POLICY,rows,None,None,None)
            journal.close()


class StagingTests(unittest.TestCase):
    def test_fresh_paused_variant_reuses_only_frozen_measurements_and_checks_assets(self):
        import stage_adaptive as staging
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'original'
            (source/'pools').mkdir(parents=True)
            (source/'batch_code').mkdir()
            (source/'batch_code/example.py').write_text('# source\n')
            assets = {}
            for name in ('vae', 'fsbo', 'dependency'):
                path = source/name
                path.write_text(name)
                assets[name] = path
            fsbo = dict(representation='finetuned_train80_VAE_posterior_mean_64',
                vae_checkpoint=str(assets['vae']), vae_sha256=staging.digest(assets['vae']),
                fsbo_weights=str(assets['fsbo']), fsbo_weights_sha256=staging.digest(assets['fsbo']),
                pinned_files={str(assets['dependency']): staging.digest(assets['dependency'])})
            staging.write(source/'fsbo_recipe.json', fsbo)
            recipe = dict(tasks=['task'], warm_start=dict(count=1),
                          fsbo_recipe=str(source/'fsbo_recipe.json'))
            staging.write(source/'batch_recipe.json', recipe)
            staging.write(source/'batch_policy.json', {})
            staging.write(source/'resources.json', {})
            staging.write(source/'pools/batch10_frozen_pool.json', dict(
                recipe_sha256=staging.digest(source/'batch_recipe.json'), tasks=dict(task=[row()])))
            staging.write(source/'pools/batch10_identity.json', dict(
                sha256=staging.digest(source/'pools/batch10_frozen_pool.json')))
            original = (source/'batch_recipe.json').read_bytes()
            destination = root/'variant'
            with patch('method.validate_pool'):
                staging.stage(source, destination)
            self.assertTrue((destination/'PAUSE').is_file())
            self.assertFalse((destination/'orpo_batch10').exists())
            self.assertEqual((source/'batch_recipe.json').read_bytes(), original)
            new_recipe = json.loads((destination/'batch_recipe.json').read_text())
            self.assertTrue(new_recipe['adaptive_fsbo']['enabled'])
            self.assertEqual(new_recipe['adaptive_fsbo']['pool_size'], 128)
            imported = json.loads((destination/'pools/batch10_frozen_pool.json').read_text())
            self.assertEqual(imported['tasks']['task'], [row()])
            self.assertEqual(imported['recipe_sha256'], staging.digest(destination/'batch_recipe.json'))
            with self.assertRaises(ValueError):
                staging.stage(source, destination)
            assets['vae'].write_text('corrupt')
            with patch('method.validate_pool'), self.assertRaisesRegex(ValueError, 'checkpoint digest'):
                staging.stage(source, root/'bad')
            self.assertFalse((root/'bad').exists())

if __name__ == '__main__':
    unittest.main()
