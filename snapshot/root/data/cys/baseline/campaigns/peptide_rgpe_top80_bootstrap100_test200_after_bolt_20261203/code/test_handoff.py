"""Verify that incomplete or corrupt BOLT results cannot release live resources."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import dependency_queue
import runtime
import host


class HandoffTests(unittest.TestCase):
    def test_waiting_dependency_never_deploys(self):
        with patch.object(dependency_queue,'paused',return_value=False), \
             patch.object(dependency_queue,'dependency_status',return_value={'ready':False,'completed':199,'total':200}), \
             patch.object(dependency_queue,'overlap_status',return_value={'ready':False}), \
             patch.object(dependency_queue,'remote') as remote, \
             patch.object(dependency_queue,'spawn') as spawn:
            result=dependency_queue.tick()
            self.assertEqual(result['state'],'queued_after_query_bolt')
            remote.assert_not_called();spawn.assert_not_called()

    def test_pause_prevents_dependency_and_deployment(self):
        with patch.object(dependency_queue,'paused',return_value=True), \
             patch.object(dependency_queue,'dependency_status') as check, \
             patch.object(dependency_queue,'remote') as remote:
            self.assertEqual(dependency_queue.tick()['state'],'paused')
            check.assert_not_called();remote.assert_not_called()

    def test_all200_completions_must_match_identity_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);tasks=['q%d'%i for i in range(200)]
            (root/'recipe.json').write_text(json.dumps({'tasks':tasks}))
            digest=hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest()
            cfg={'dependency':str(root),'dependency_recipe_sha256':digest}
            with patch.object(runtime,'plan',return_value=cfg):
                self.assertFalse(runtime.dependency_status()['ready'])
                for task in tasks:
                    p=root/'runs'/task/'complete.json';p.parent.mkdir(parents=True)
                    p.write_text(json.dumps({'status':'complete','rows':[{}]*800,
                        'identity':{'task':task,'recipe_sha256':digest}}))
                self.assertEqual(len(runtime.dependency_status(validate=True)['evidence']),200)
                p=root/'runs/q199/complete.json';bad=json.loads(p.read_text());bad['rows'].pop()
                p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):runtime.dependency_status(validate=True)
                bad['rows'].append({});bad['identity']['task']='wrong'
                p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):runtime.dependency_status(validate=True)

    def test_closed_gate_prevents_gpu_resource_release(self):
        with patch.object(host.socket,'gethostname',return_value=runtime.plan()['gpu_hostname']), \
             patch.object(host,'require_gate',side_effect=RuntimeError('closed')), \
             patch.object(host,'retire_extra_query_vae') as retire, \
             patch.object(host,'spawn') as spawn:
            with self.assertRaises(RuntimeError):host.gpu()
            retire.assert_not_called();spawn.assert_not_called()

    def test_closed_gate_prevents_database_shutdown(self):
        name='LLMOptimizer4'
        with patch.object(host.socket,'gethostname',return_value=runtime.plan()['hosts'][name]['hostname']), \
             patch.object(host,'require_gate',side_effect=RuntimeError('closed')), \
             patch.object(host,'release_databases') as release:
            with self.assertRaises(RuntimeError):host.cpu(name)
            release.assert_not_called()

    def test_overlap_rejects_any_other_unfinished_query(self):
        cfg=runtime.plan()
        cfg['hosts'].pop('Controller',None)
        cfg['overlap']={'enabled':True,'minimum_completed':199,'protected_tasks':['CEB_8A344']}
        with patch.object(runtime,'plan',return_value=cfg), \
             patch.object(runtime,'dependency_status',return_value={'completed':199,'missing_tasks':['other']}):
            self.assertFalse(runtime.overlap_status()['ready'])

    def test_overlap_rejects_controller_without_explicit_allocation(self):
        cfg=runtime.plan();cfg['hosts']=dict(cfg['hosts'],Controller={})
        cfg['overlap']={'enabled':True}
        with patch.object(runtime,'plan',return_value=cfg):
            with self.assertRaises(RuntimeError):runtime.overlap_status()

    def test_protected_identity_mismatch_blocks_overlap(self):
        cfg=runtime.plan();cfg['hosts'].pop('Controller',None)
        cfg['overlap']={'enabled':True,'minimum_completed':199,
            'protected_tasks':['CEB_8A344'],'protected_identity':{'endpoint':'expected'}}
        with patch.object(runtime,'plan',return_value=cfg), \
             patch.object(runtime,'dependency_status',return_value={'completed':199,'missing_tasks':['CEB_8A344']}), \
             patch.object(runtime,'load',return_value={'endpoint':'wrong'}):
            with self.assertRaises(RuntimeError):runtime.overlap_status()

    def test_overlap_tick_deploys_only_configured_idle_hosts(self):
        dep={'ready':False,'completed':199,'total':200,'missing_tasks':['CEB_8A344']}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(dependency_queue,'ROOT',Path(directory)), \
             patch.object(dependency_queue,'paused',return_value=False), \
             patch.object(dependency_queue,'dependency_status',return_value=dep), \
             patch.object(dependency_queue,'overlap_status',return_value={'ready':True,'dependency':dep}), \
             patch.object(dependency_queue,'verify_pins'), \
             patch.object(dependency_queue,'atomic'), \
             patch.object(dependency_queue,'forwards'), \
             patch.object(dependency_queue,'remote'), \
             patch.object(dependency_queue,'on_host') as remote:
            result=dependency_queue.tick()
            self.assertEqual(result['state'],'running_alongside_bolt')
            self.assertEqual(set(c.args[0] for c in remote.call_args_list),
                set(runtime.plan()['hosts']) | {runtime.plan()['gpu_host']})

    def test_authorized_controller_preserves_dependency_database(self):
        cfg=runtime.plan();spec=cfg['hosts']['Controller']
        with patch.object(host.socket,'gethostname',return_value=spec['hostname']), \
             patch.object(host,'require_gate'),patch.object(host,'verify_pins'), \
             patch.object(host,'assert_no_dependency_task') as check, \
             patch.object(host,'release_databases') as release, \
             patch.object(host,'spawn'),patch.object(host,'alive',return_value=False):
            host.cpu('Controller')
            check.assert_called_once_with(allow_protected=True)
            release.assert_not_called()

    def test_controller_cpus_and_tasks_are_disjoint(self):
        cfg=runtime.plan();spec=cfg['hosts']['Controller']
        expected=set(range(4,32)) if cfg['overlap']['enabled'] else set(range(2,32))
        self.assertEqual(set(spec['cpu_ids']),expected)
        self.assertFalse(set(spec['cpu_ids']) & set(cfg['overlap']['controller_reserved_cpus']))
        tasks=[t for h in cfg['hosts'].values() for t in h['tasks']]
        self.assertEqual(len(tasks),len(set(tasks)))
        self.assertEqual(set(tasks),set(runtime.load(runtime.ROOT/'rgpe/recipe.json')['allowed_tasks']))

    def test_full_completion_transitions_without_restarting_workers(self):
        dep={'ready':True,'completed':200,'total':200,'missing_tasks':[]}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(dependency_queue,'ROOT',Path(directory)), \
             patch.object(dependency_queue,'paused',return_value=False), \
             patch.object(dependency_queue,'dependency_status',return_value=dep), \
             patch.object(dependency_queue,'verify_pins'), \
             patch.object(dependency_queue,'atomic'), \
             patch.object(dependency_queue,'forwards'), \
             patch.object(dependency_queue,'on_host'), \
             patch.object(dependency_queue,'remote'):
            result=dependency_queue.tick()
            self.assertEqual(result['state'],'running')
            self.assertFalse(result['overlap'])


if __name__=='__main__':unittest.main()
