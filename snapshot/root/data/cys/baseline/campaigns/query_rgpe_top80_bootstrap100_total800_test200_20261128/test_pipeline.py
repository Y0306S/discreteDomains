"""Bounded scheduling and initialization checks, with no SQL or GPU calls."""
import copy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from common import *

class PipelineTests(unittest.TestCase):
    def test_incomplete_bolt_never_opens_gate(self):
        self.assertFalse(bolt_ready({'tasks':[]},{'completed_tasks':199,'total_tasks':200}))
    def test_wrong_task_count_never_opens_gate(self):
        self.assertFalse(bolt_ready({'tasks':[]},{'completed_tasks':200,'total_tasks':201}))
    def test_count_alone_cannot_open_gate(self):
        with tempfile.TemporaryDirectory() as folder,patch('common.BOLT',Path(folder)):
            self.assertFalse(bolt_ready({'tasks':['missing']},{'completed_tasks':200,'total_tasks':200}))
    def test_full_gate_requires_completion_files(self):
        with tempfile.TemporaryDirectory() as folder,patch('common.BOLT',Path(folder)):
            path=Path(folder)/'runs'/'a'/'complete.json';path.parent.mkdir(parents=True);path.write_text('{}')
            self.assertTrue(bolt_ready({'tasks':['a']},{'completed_tasks':200,'total_tasks':200}))
    def test_real_configuration_and_initialization(self):
        cfg=verify_files();bolt=load(BOLT/'recipe.json');pool=load(cfg['pool_path'])['tasks']
        original_pool=load(bolt['pool_path'])['tasks']
        self.assertEqual(cfg['tasks'],bolt['tasks']);self.assertEqual(len(cfg['tasks']),200)
        self.assertEqual(30+cfg['rounds']*cfg['batch_size'],800)
        self.assertEqual(cfg['source_count'],788);self.assertEqual(len(cfg['excluded_source_tasks']),12)
        self.assertFalse(set(cfg['rgpe_sources'])&set(cfg['tasks']))
        self.assertEqual(cfg['pool_sha256'],bolt['pool_sha256'])
        for task in cfg['tasks']:self.assertEqual(pool[task],original_pool[task])
    def test_sobol_candidates_match_native_box_and_center(self):
        import torch
        from task import candidate_pool
        torch.manual_seed(19);center=torch.linspace(-1,1,64);length=.8
        x=candidate_pool(center,length,1500)
        self.assertEqual(tuple(x.shape),(1500,64));self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.all(x>=center-4*length));self.assertTrue(torch.all(x<=center+4*length))
        self.assertTrue(torch.all((x!=center).sum(dim=1)>0))
    def test_source_ranking_and_stable_ties(self):
        import numpy as np
        sys.path[:0]=[str(REFERENCE/'code'),str(TOOLS)]
        from source_screen import ranking_loss,select_indices
        y=np.array([1,2,2,4]);self.assertEqual(ranking_loss(y,y),0)
        chosen,losses=select_indices(np.tile(y,(788,1)),y,80)
        np.testing.assert_array_equal(chosen,np.arange(80));self.assertTrue(np.all(losses==0))
    def test_recipe_rejects_random_or_decoder_substitutions(self):
        cfg=recipe();self.assertFalse(cfg['proposal_policy']['random_fallback'])
        self.assertEqual(cfg['proposal_policy']['decoder_substitution'],'reject_and_count_as_rejected_proposal')

if __name__=='__main__':unittest.main()
