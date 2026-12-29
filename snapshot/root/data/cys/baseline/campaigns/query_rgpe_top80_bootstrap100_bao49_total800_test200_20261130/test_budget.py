"""Exercise the campaign measurement loop with a fake oracle; no SQL/GPU calls."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


class BudgetTests(unittest.TestCase):
    def test_resume_keeps_bao49_and_measures751_with_final_partial_batch(self):
        path=Path(__file__).with_name('runner.py')
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_task')
        measured=[];store={};once={}
        class Journal:
            def __init__(self,*args):pass
            def get(self,key):return store.get(key)
            def put(self,key,value):store[key]=value
            def once(self,key,argument,call,measurement=False):
                if key not in once:once[key]=call()
                return once[key]
            def close(self):pass
        class Turbo:
            def __init__(self,**values):self.__dict__.update(values)
        rows=[dict(plan=[i],runtime=float(i+1),censored=False,z=[0.]*64) for i in range(49)]
        def atomic(path,value):Path(path).write_text(json.dumps(value))
        def evaluate(plan):measured.append(plan);return dict(runtime=1.,censored=False)
        def next_batch(task,state,vae,number):
            return dict(items=[dict(plan=[49+(number-1)*10+i]) for i in range(min(10,800-len(state['rows'])))],fit={},rejected=[])
        def observed(plan,result,index,source):return dict(result,plan=plan,observation_index=index)
        cfg=dict(warm_start_rows=49,total_observations=800,rounds=76,batch_size=10,vae_pool='unused',seed=1)
        env=dict(recipe=lambda:cfg,validate_pins=lambda:None,load_pool=lambda task:rows,
            valid_fallback=lambda task,rows:rows[0]['plan'],
            QueryVAEBackend=lambda *a,**k:SimpleNamespace(pool=SimpleNamespace(endpoints=['unused'])),
            make_initial=lambda *a:dict(rows=list(rows),rounds=[],turbo=dict(best_value=-1.,restart_triggered=False)),
            Journal=Journal,identity=lambda task:{},oracle=lambda task:evaluate,next_batch=next_batch,
            observed=observed,atomic=atomic,best=lambda rows:min(r['runtime'] for r in rows),
            encode_rows=lambda vae,rows:[[0.]*64 for _ in rows],
            lolbo=SimpleNamespace(TurboState=Turbo,update_state=lambda state,scores:state),os=os,types=types,time=time)
        fake_torch=SimpleNamespace(set_num_threads=lambda n:None,set_num_interop_threads=lambda n:None,
            tensor=lambda *a,**k:SimpleNamespace(view=lambda *a:None),float32=None)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
        with tempfile.TemporaryDirectory() as folder,patch.dict(sys.modules,torch=fake_torch):
            env['ROOT']=Path(folder)
            env['run_task']('task',max_rounds=1)
            self.assertEqual(len(measured),10)
            self.assertFalse((Path(folder)/'runs/task/complete.json').exists())
            env['run_task']('task')
            result=json.loads((Path(folder)/'runs/task/complete.json').read_text())
            self.assertEqual(len(measured),751)
            self.assertEqual(len(result['rows']),800)
            self.assertEqual(len(result['rounds']),76)
            self.assertEqual(result['attempts'],751)
            self.assertEqual(result['rows'][:49],rows)


if __name__=='__main__':unittest.main()
