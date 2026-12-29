import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221')
sys.path.insert(0,'/root/data/cys/llmoptimizer_benchmark/tools')
from peptide_transfer_models import receive,send
recipe=json.loads((ROOT/'rgpe/recipe.json').read_text())
initial=np.load(str(ROOT/'prefilter/pep_104/initialization.npz'))
def start():
 return subprocess.Popen([recipe['model_python'],str(ROOT/'code/worker.py'),'--endpoint','http://127.0.0.1:22940','--task','pep_104'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',RGPE_CPU_THREADS='2',RGPE_CPUSET='0,1'))
def req(child,op,**values):
 send(child.stdin,dict(op=op,**values));reply=receive(child.stdout)
 if reply is None or reply.get('error'):raise RuntimeError(reply)
 return reply.get('result')
started=time.time();p=start()
try:
 fit=req(p,'fit',x=initial['x'],score=-initial['mic'],seed=700001,fit_round=40)
 assert fit['source_models']==8 and len(fit['weights'])==9
 snapshot=req(p,'snapshot')
 x=np.tile(initial['x'],(5,1))+np.random.RandomState(3).normal(0,.05,(500,256))
 screen=req(p,'screen',candidates=x,best_mic=float(initial['mic'].min()))
 assert len(screen['indices'])==100
 selected=x[screen['indices']]
 before=req(p,'sample',candidates=selected,count=50,seed=700002)['draws']
 send(p.stdin,dict(op='fit',fit_round=41,seed=1,x=initial['x'],score=-initial['mic']))
 rejected=receive(p.stdout)
 assert 'forbidden after round40' in rejected.get('error','')
 req(p,'close');p.wait(timeout=15)
 p=start();restored=req(p,'restore',payload=snapshot)
 after=req(p,'sample',candidates=selected,count=50,seed=700002)['draws']
 assert np.allclose(before,after,rtol=1e-10,atol=1e-10),np.max(np.abs(before-after))
 report=dict(passed=True,real_initialization_observations=100,source_models=8,
   ensemble_components=len(fit['weights']),candidate_pool=500,shortlist=100,draws=list(before.shape),
   snapshot_bytes=len(snapshot),snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
   fresh_process_restore_max_error=float(np.max(np.abs(before-after))),round41_fit_rejected=True,
   optimizer_restarts=fit['target_optimizer_restarts'],oracle_calls=0,seconds=time.time()-started)
 (ROOT/'evidence/live_model_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report),flush=True)
finally:
 if p.poll() is None:
  try:req(p,'close');p.wait(timeout=20)
  except Exception:p.terminate()
