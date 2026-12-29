#!/usr/bin/env python3
"""Finite two-stage backup gate. Never starts GPU training or changes other jobs."""
import fcntl,json,logging,os,shutil,sqlite3,sys,tarfile,time,traceback
from pathlib import Path
from runtime import R,atomic,read,sha,lock
REPO='shansoround/discrete-domains-results'
def publish(stage,prefix):
 cfg=read('/root/data/discreteDomains-upload-supervisor/config.json');os.environ.update(cfg['env']);os.environ['HF_TOKEN_PATH']='/root/.cache/huggingface/token';os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
 logging.disable(logging.CRITICAL);sys.path.insert(0,'/root/discreteDomains/migration')
 from upload_tuning import configure_upload_route,verify_json_object
 configure_upload_route()
 import httpx
 from huggingface_hub import HfApi,set_client_factory
 set_client_factory(lambda:httpx.Client(timeout=httpx.Timeout(120,connect=15),follow_redirects=True))
 api=HfApi();assert api.whoami()['name']=='shansoround'
 commit=api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(stage),path_in_repo=prefix,ignore_patterns=['.cache/**'],commit_message='Save online BOLT query cohort2 '+prefix)
 info=api.repo_info(REPO,repo_type='dataset',revision=commit.oid,files_metadata=True);entries={f.rfilename:f for f in info.siblings}
 for p in stage.iterdir():
  if p.is_file():verify_json_object(entries[prefix+'/'+p.name],p)
 return dict(repo_id=REPO,prefix=prefix,revision=commit.oid,verified=True,files={p.name:sha(p) for p in stage.iterdir() if p.is_file()},url=f'https://huggingface.co/datasets/{REPO}/tree/{commit.oid}/{prefix}',at=time.time())
def export(kind,c):
 dest=R/'publication'/kind;dest.mkdir(parents=True,exist_ok=True);raw=dest/'raw';raw.mkdir(exist_ok=True);summaries=[]
 for t in c['tasks']:
  src=R/'runs'/t;dst=raw/t;dst.mkdir(exist_ok=True)
  if kind=='warm50_scored':
   v=read(src/'warm50_measured.json');assert v['task']==t and len(v['rows'])==50 and v['new_evaluations']==20 and v['additional_pool_sha256']==c['additional_pool_sha256']
   shutil.copy2(src/'warm50_measured.json',dst/'warm50_measured.json')
   summaries.append(dict(task=t,observations=50,new_evaluations=20))
  else:
   v=read(src/'complete.json');assert v['identity']['task']==t and v['identity']['recipe_sha256']==sha(R/'recipe.json')
   assert v['status']=='complete' and len(v['rows'])==800 and len(v['rounds'])==75 and v['attempts']==770 and v['bolt_evaluations']==750
   for f in src.iterdir():
    if not f.is_file() or f.suffix in ['.lock','.log','.tmp'] or f.name.endswith('-journal'):continue
    if f.suffix=='.sqlite':
     with sqlite3.connect(f.as_uri()+'?mode=ro',uri=True) as origin,sqlite3.connect(dst/f.name) as backup:
      origin.backup(backup);assert backup.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    else:shutil.copy2(f,dst/f.name)
   summaries.append(dict(task=t,observations=800,new_evaluations=770,bolt_evaluations=750,rounds=75,best_runtime=v['best_runtime'],censored=sum(bool(x['censored']) for x in v['rows'])))
 for name in ['recipe.json','allocation.json','operational_pins.json','runtime.py','preflight.py','finish_and_publish.py','test_warm20.py','test_failure_isolation.py','random_feasible_fallback_20261129.json','README.md']:
  shutil.copy2(R/name,raw/name)
 shutil.copytree(R/'code',raw/'code',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copytree(R/'services',raw/'services',dirs_exist_ok=True)
 for source in ['pool_path','additional_pool_path']:shutil.copy2(c[source],raw/Path(c[source]).name)
 atomic(dest/'summary.json',dict(stage=kind,domain='query',cohort=2,tasks=summaries,task_count=50,model_weights_included=False,rounds=75,total_configurations_per_task=800,at=time.time()))
 manifest=[dict(path=str(p.relative_to(raw)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(raw.rglob('*')) if p.is_file()]
 atomic(dest/'manifest.json',dict(files=manifest,recipe_sha256=sha(R/'recipe.json'),at=time.time()))
 with tarfile.open(dest/'results.tar.gz','w:gz',compresslevel=3) as tar:tar.add(raw,arcname='results')
 stage=dest/'upload';stage.mkdir(exist_ok=True)
 for name in ['summary.json','manifest.json','results.tar.gz']:shutil.copy2(dest/name,stage/name)
 (stage/'README.md').write_text(f'# Online BOLT query cohort 2: {kind}\n\n50 fixed held-out query tasks (tasks51–100). Original author query VAE; five-epoch Qwen3.5-9B round1 warm-start model. 50 starts =30 measured shared +20 new. Final budget800=50+75batches of10. All censoring and raw measurements retained. Model weight tensors excluded. CPU evaluation only; next cumulative GPU training requires a manual hardware handoff.\n')
 return stage
def main():
 with lock(R/'locks/publication.lock'):
  c=read(R/'recipe.json')
  for kind,filename in [('warm50_scored','warm50_measured.json'),('completed50_total800','complete.json')]:
   receipt=R/'publication'/kind/'hf_publication.json'
   if receipt.exists() and read(receipt).get('verified'):continue
   while True:
    done=[t for t in c['tasks'] if (R/'runs'/t/filename).exists()]
    failures=[t for t in c['tasks'] if (R/'runs'/t/'failed.json').exists()]
    atomic(R/'publication/status.json',dict(stage='waiting_for_'+kind,complete=len(done),tasks=50,failed=failures,at=time.time()))
    if len(done)==50:break
    time.sleep(30)
   stage=export(kind,c);prefix='bolt-online-qwen35-query-cohort2-'+kind.replace('_','-')+'-20261223'
   for attempt in range(3):
    try:result=publish(stage,prefix);break
    except Exception as exc:
     atomic(R/'publication/upload_error.json',dict(kind=kind,attempt=attempt+1,error_type=type(exc).__name__,at=time.time()))
     if attempt==2:raise
     time.sleep(30)
   atomic(receipt,result)
  atomic(R/'COMPLETE_AND_BACKED_UP.json',dict(status='complete_waiting_for_manual_gpu_handoff',tasks=50,observations_per_task=800,rounds=75,training_started=False,huggingface=read(receipt),at=time.time()))
  atomic(R/'publication/status.json',dict(stage='complete_and_backed_up',tasks=50,at=time.time()))
if __name__=='__main__':main()
