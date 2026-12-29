from pathlib import Path
import ast,hashlib,importlib.util,json,sys,tempfile,time
r=Path(__file__).resolve().parents[2];sys.path.insert(0,str(r/'code'))
from common import atomic,read,sha
spec=importlib.util.spec_from_file_location('initial_timeout_test',r/'code/query_random_init.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
cfg=read(r/'config.json');pools=read(r/'query/initialization.json')
assert set(cfg['query_initialization_overrides'])=={'CEB_11B63'}
other=next(t for t in pools if t!='CEB_11B63')
checks={}
with tempfile.TemporaryDirectory(prefix='fsbo_init100_test_') as tmp:
 root=Path(tmp);m.ROOT=root
 atomic(root/'config.json',cfg)
 atomic(root/'query/initialization.json',{t:pools[t] for t in ['CEB_11B63',other]})
 for task,expected in [('CEB_11B63',100.),(other,50.)]:
  calls=[]
  def oracle(plan,timeout):
   calls.append((plan,timeout))
   return dict(runtime=80. if timeout==100. else 3.,censored=0,status='completed')
  result=m.ensure(task,oracle,lambda:False)
  assert len(calls)==50 and all(t==expected for p,t in calls)
  assert [p for p,t in calls]==[p['plan'] for p in pools[task]['plans']]
  assert result['identity']['statement_timeout_seconds']==expected
  if task=='CEB_11B63':assert result['identity']['measurement_attempt']==2
  else:assert 'measurement_attempt' not in result['identity']
  assert m.ensure(task,lambda *x:(_ for _ in ()).throw(AssertionError('SQL replay')),lambda:False)==result
 checks['scoped_100_second_override_all_50_same_plans']=True
 checks['other_task_keeps_50_and_original_identity']=True
 checks['durable_receipts_prevent_replay']=True
 # An unknown outcome remains a hold; no automatic timeout-extension replay.
 task='CEB_11B63';directory=root/'query/random_initialization'/task
 (directory/'complete.json').unlink();(directory/'item00.json').unlink()
 identity=result['identity'] if result['identity']['task']==task else read(directory/'item01.json')['identity']
 atomic(directory/'oracle_unknown.json',dict(identity=identity,index=0,plan=pools[task]['plans'][0]['plan'],started=time.time()))
 try:m.ensure(task,lambda *x:(_ for _ in ()).throw(AssertionError('SQL replay')),lambda:False)
 except RuntimeError as exc:assert 'Unresolved initialization SQL outcome' in str(exc)
 else:raise AssertionError('Unknown SQL was not held')
 checks['unknown_outcomes_still_hold']=True
 (directory/'oracle_unknown.json').unlink()
 # All-censored initial pools must still block; no fabricated feasible incumbent.
 for p in directory.glob('item*.json'):p.unlink()
 try:m.ensure(task,lambda p,t:dict(runtime=t,censored=1,status='timeout'),lambda:False)
 except RuntimeError as exc:assert 'All 50 random initial plans censored' in str(exc)
 else:raise AssertionError('All-censored pool incorrectly passed')
 assert len(list(directory.glob('item*.json')))==50 and not (directory/'complete.json').exists()
 checks['all_censored_guard_preserved']=True
worker=ast.parse((r/'code/worker.py').read_text())
calls=[n for n in ast.walk(worker) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='oracle']
assert len(calls)==1 and isinstance(calls[0].args[1],ast.Constant) and calls[0].args[1].value==50.
checks['acquisition_oracle_call_remains_50_seconds']=True
assert cfg['group_size']==50 and cfg['meta_steps']==100000
checks['all50_training_barrier_and_budget_unchanged']=True
atomic(Path(__file__).parent/'tests.json',dict(passed=True,at=time.time(),checks=checks))
print(json.dumps(checks))
