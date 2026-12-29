import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import common
import controller
import stages


class CycleTests(unittest.TestCase):
    def test_query_dispatch_uses_only_enabled_hosts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            common.atomic(root / 'allocation.json', {'hosts': {
                'Controller': {'slots':[]}, 'LLMOptimizer4': {'slots':[{'slot':0}]},
                'LLMOptimizer5': {'slots':[{'slot':0}]}}})
            with patch.object(controller, 'OPS', root), \
                    patch.object(controller, 'evaluation', return_value=root):
                obj = controller.Controller(60)
                with patch.object(obj, 'run_job') as launch:
                    obj.ensure_evaluation('query', 3)
                self.assertEqual([c.args[0] for c in launch.call_args_list],
                    ['query-3-cpu-LLMOptimizer4', 'query-3-cpu-LLMOptimizer5'])

    def test_four_gpu_admission_serializes_domains_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            self.assertEqual(controller.GPU_GROUPS['query'], [0, 1, 2, 3])
            self.assertEqual(controller.GPU_GROUPS['taskset'], [0, 1, 2, 3])
            with patch.object(obj, 'gpu_idle', return_value=True):
                self.assertTrue(obj.gpu_stage_available('query-3-train'))
            obj.state['jobs']['query-3-train'] = {'pid':123}
            with patch.object(controller, 'alive', side_effect=lambda record: bool(record.get('pid'))), \
                    patch.object(obj, 'gpu_idle', return_value=True), \
                    patch.object(controller.subprocess, 'Popen', side_effect=AssertionError('GPU overlap')):
                self.assertEqual(obj.run_job('taskset-3-train', ['unused']), 'waiting_for_shared_gpus')
                self.assertEqual(obj.run_job('taskset-4-generate-00', ['unused']), 'waiting_for_shared_gpus')
            obj.state['jobs'] = {'taskset-4-generate-00': {'pid':456}}
            with patch.object(controller, 'alive', return_value=True), \
                    patch.object(obj, 'gpu_idle', return_value=False):
                self.assertTrue(obj.gpu_stage_available('taskset-4-generate-01'))
                self.assertFalse(obj.gpu_stage_available('query-4-generate-00'))
                self.assertFalse(obj.gpu_stage_available('taskset-3-train'))
            with patch.object(controller, 'alive', return_value=False), \
                    patch.object(obj, 'gpu_idle', return_value=True):
                self.assertTrue(obj.gpu_stage_available('query-3-train'))
            with patch.object(controller, 'alive', return_value=False), \
                    patch.object(obj, 'gpu_idle', return_value=False):
                self.assertFalse(obj.gpu_stage_available('query-3-train'))

    def test_missing_gpu_does_not_admit_stage(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            with patch.object(controller.subprocess, 'check_output', return_value='0, 0\n1, 0\n'):
                self.assertFalse(obj.gpu_idle('query'))

    def test_infrastructure_hold_reports_progress_without_replaying_sql(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            common.atomic(Path(folder) / 'DOMAIN_HOLDS.json', {'query': {'reason':'storage I/O errors'}})
            obj = controller.Controller(60)
            with patch.object(controller, 'evaluation_progress', return_value={'complete_tasks':25}), \
                    patch.object(obj, 'advance', side_effect=AssertionError('held domain')), \
                    patch.object(obj, 'ensure_evaluation', side_effect=AssertionError('held SQL')):
                obj.domain_tick('query')
            self.assertEqual(obj.state['domains']['query']['evaluation']['complete_tasks'], 25)
            self.assertEqual(obj.state['domains']['query']['stage'], 'held_for_infrastructure_review')

    def test_all_50_barrier(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            with patch.object(controller, 'evaluation_progress', return_value={
                'complete_tasks':49, 'tasks':50, 'observations':39999, 'failed_tasks':[]}), \
                    patch.object(obj, 'advance', side_effect=AssertionError('must wait for task50')), \
                    patch.object(obj, 'ensure_evaluation') as keep_running:
                obj.domain_tick('query')
                self.assertEqual(obj.state['domains']['query']['stage'], 'cpu_evaluating')
                keep_running.assert_called_once_with('query', 2)

    def test_complete_cohort_promotes_to_cumulative_training(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            with patch.object(controller, 'evaluation_progress', return_value={
                'complete_tasks':50, 'tasks':50, 'observations':40000, 'failed_tasks':[]}), \
                    patch.object(obj, 'advance', return_value=False) as promote:
                obj.domain_tick('query')
                promote.assert_called_once_with('query', 2)
                self.assertIn('query-2-evaluation', obj.state['backups'])

    def test_model_is_base_for_each_cohort(self):
        import yaml
        cfg = yaml.safe_load((common.ROOT / 'round1/training/query.yaml').read_text())
        self.assertEqual(cfg['model_name_or_path'], common.BASE)
        self.assertEqual(cfg['finetuning_type'], 'full')
        self.assertEqual(cfg['num_train_epochs'], 5)
        for domain in ['query', 'taskset']:
            for completed in [2, 3]:
                trained = set(common.tasks(domain)[:completed * 50])
                held_out = set(common.cohort_tasks(domain, completed + 1))
                self.assertEqual(len(held_out), 50)
                self.assertFalse(trained & held_out)

    def test_query_labels_exclude_censoring_and_duplicates(self):
        rows = [dict(runtime=i + 1, observation_index=i, plan=[i], first_occurrence=True,
                     feasible=True, censored=False) for i in range(10)]
        rows += [dict(rows[0], runtime=.001, censored=True),
                 dict(rows[0], runtime=.001, first_occurrence=False),
                 dict(rows[0], runtime=float('nan')),
                 dict(rows[0], runtime=200)]
        picked = stages.select_labels(rows, 'query')
        self.assertEqual([r[0] for r in picked], list(range(1, 11)))

    def test_taskset_labels_exclude_failed_and_nonfinite(self):
        rows = [dict(status='success', attempt=i + 1, config={'x':i},
                     evaluation={'objective':i / 10}) for i in range(10)]
        rows += [dict(status='failure', attempt=11, config={'x':11}, evaluation={'objective':-100}),
                 dict(status='success', attempt=12, config={'x':12}, evaluation={'objective':float('inf')})]
        self.assertEqual(len(stages.select_labels(rows, 'taskset')), 10)
        with self.assertRaises(ValueError):
            stages.select_labels(rows[:9], 'taskset')

    def test_failed_upload_remains_pending_and_does_not_change_domain_state(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            obj.state['domains']['query'] = {'stage':'cpu_evaluating'}
            obj.backup('query', 2, 'evaluation')
            with patch.object(obj, 'run_job', return_value='retry_wait'):
                obj.backup_tick()
            self.assertEqual(obj.state['domains']['query']['stage'], 'cpu_evaluating')
            self.assertEqual(obj.state['backups']['query-2-evaluation']['status'], 'retry_wait')

    def test_live_job_is_not_duplicated_after_controller_restart(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            obj.state['jobs']['query-train'] = dict(status='running', pid=123, start_ticks='456')
            with patch.object(controller, 'alive', return_value=True), \
                    patch.object(controller.subprocess, 'Popen', side_effect=AssertionError('duplicate job')):
                self.assertEqual(obj.run_job('query-train', ['unused']), 'running')

    def test_training_generation_and_cpu_handoff_gates(self):
        for domain in ['query', 'taskset']:
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                trained = root / 'training'
                trained.mkdir()
                out = root / 'generation'
                cpu = root / 'cpu'
                with patch.object(controller, 'OPS', root), \
                        patch.object(controller, 'stage_root', return_value=trained), \
                        patch.object(controller, 'generation', return_value=out), \
                        patch.object(controller, 'evaluation', return_value=cpu):
                    obj = controller.Controller(60)
                    obj.state['domains'][domain] = {}
                    with patch.object(obj, 'run_job', return_value='running') as launch, \
                            patch.object(obj, 'gpu_idle', return_value=True), \
                            patch.object(obj, 'generation_complete', return_value=False) as generated:
                        self.assertFalse(obj.advance(domain, 2))
                        self.assertEqual(launch.call_args.args[0], f'{domain}-2-build')
                        generated.assert_not_called()
                        (trained / 'prepared.json').touch()
                        launch.reset_mock()
                        self.assertFalse(obj.advance(domain, 2))
                        self.assertEqual(launch.call_args.args[0], f'{domain}-2-train')
                        generated.assert_not_called()
                        (trained / 'TRAINED.json').touch()
                        launch.reset_mock()
                        self.assertFalse(obj.advance(domain, 2))
                        self.assertEqual(launch.call_count, 16)
                        self.assertTrue(all('-generate-' in call.args[0] for call in launch.call_args_list))
                        generated.return_value = True
                        launch.reset_mock()
                        self.assertFalse(obj.advance(domain, 2))
                        self.assertEqual(launch.call_args.args[0], f'{domain}-3-prepare')
                        cpu.mkdir()
                        (cpu / 'PREPARED.json').touch()
                        launch.reset_mock()
                        self.assertTrue(obj.advance(domain, 2))
                        launch.assert_not_called()

    def test_cpu_launch_waits_for_ready_generation(self):
        for ready in [False, True]:
            with self.subTest(ready=ready), tempfile.TemporaryDirectory() as folder, \
                    patch.object(controller, 'OPS', Path(folder)):
                obj = controller.Controller(60)
                progress = [dict(complete_tasks=50, tasks=50, observations=40000, failed_tasks=[])] * 2
                progress.append(dict(complete_tasks=0, tasks=50, observations=0, failed_tasks=[]))
                with patch.object(controller, 'evaluation_progress', side_effect=progress), \
                        patch.object(obj, 'advance', return_value=ready), \
                        patch.object(obj, 'ensure_evaluation') as launch:
                    obj.domain_tick('query')
                    if ready:
                        launch.assert_called_once_with('query', 3)
                    else:
                        launch.assert_not_called()

    def test_resize_holds_new_training_and_cpu_but_adopts_live_work(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, 'OPS', Path(folder)):
            obj = controller.Controller(60)
            common.atomic(Path(folder) / 'RESIZE_REQUEST.json', dict(domain='taskset', cohort=3))
            with patch.object(controller.subprocess, 'Popen', side_effect=AssertionError('new scientific job')):
                self.assertEqual(obj.run_job('query-3-train', ['unused']), 'held_for_gpu_resize')
                self.assertEqual(obj.run_job('taskset-3-cpu', ['unused']), 'held_for_gpu_resize')
                obj.state['jobs']['query-3-cpu'] = dict(pid=123, start_ticks='456')
                with patch.object(controller, 'alive', return_value=True):
                    self.assertEqual(obj.run_job('query-3-cpu', ['unused']), 'running')

    def test_resize_waits_for_generation_upload_and_gpu_release(self):
        for barrier in ['generation', 'upload', 'worker', 'gpu', 'ready']:
            with self.subTest(barrier=barrier), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                out = root / 'generation'
                out.mkdir()
                names = [f'task{i}' for i in range(50)]
                for task in names[:49 if barrier == 'generation' else 50]:
                    (out / (task + '.json')).touch()
                if barrier not in ['generation', 'upload']:
                    common.atomic(root / 'backups/taskset-3-generation/hf_publication.json', {'verified':True})
                with patch.object(controller, 'OPS', root), \
                        patch.object(controller, 'LOOP_STATE', root / 'loop.json'), \
                        patch.object(controller, 'generation', return_value=out), \
                        patch.object(controller, 'cohort_tasks', return_value=names):
                    obj = controller.Controller(60)
                    if barrier == 'worker':
                        obj.state['jobs']['generator'] = {'pid':123}
                    with patch.object(obj, 'generation_complete', return_value=True), \
                            patch.object(controller, 'alive', return_value=barrier == 'worker'), \
                            patch.object(controller.subprocess, 'check_output', return_value=(
                                '0, 20000\n' if barrier == 'gpu' else '0, 0\n1, 0\n')):
                        obj.resize_tick(dict(domain='taskset', cohort=3, target_gpus=4))
                    self.assertEqual((root / 'PAUSE').exists(), barrier == 'ready')
                    self.assertEqual((root / 'READY_FOR_4GPUS.json').exists(), barrier == 'ready')

    def test_resize_queues_generation_backup_before_holding_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trained = root / 'training'
            trained.mkdir()
            (trained / 'TRAINED.json').touch()
            (trained / 'prepared.json').touch()
            with patch.object(controller, 'OPS', root), \
                    patch.object(controller, 'stage_root', return_value=trained), \
                    patch.object(controller, 'generation', return_value=root / 'generation'):
                common.atomic(root / 'RESIZE_REQUEST.json', dict(domain='taskset', cohort=3))
                obj = controller.Controller(60)
                obj.state['domains']['taskset'] = {}
                with patch.object(obj, 'generation_complete', return_value=True), \
                        patch.object(obj, 'run_job', side_effect=AssertionError('CPU must stay held')):
                    self.assertFalse(obj.advance('taskset', 2))
                self.assertIn('taskset-3-generation', obj.state['backups'])


if __name__ == '__main__':
    unittest.main()
