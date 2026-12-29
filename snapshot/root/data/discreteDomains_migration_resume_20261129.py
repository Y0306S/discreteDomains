#!/usr/bin/env python3
import datetime,fcntl,json,os,pathlib,subprocess,sys,time
BASE=pathlib.Path('/root/data')
REPO=pathlib.Path('/root/discreteDomains')
STATE=BASE/'discreteDomains-migration-resume-20261129'
STATE.mkdir(exist_ok=True)
lock=(STATE/'resume.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,HF_ENDPOINT='https://hf-mirror.com',HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
def status(**fields):
 p=STATE/'status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**fields),indent=2)+'\n');tmp.replace(p)
def spawn(args,name):
 log=(STATE/(name+'.log')).open('a')
 child=subprocess.Popen([sys.executable,'-u',*args],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
 log.close();return child
jobs=[
 ('ml-taskset-reports','ml-taskset','ml-taskset-reports',True),
 ('query-peptide-supplement','query-peptide-supplement','query-peptide-supplement',False),
 ('query-peptide','query-peptide','',False),
 ('ml-taskset','ml-taskset','ml-taskset',False),
]
finished=[];model=None
for name,scope,prefix,reports in jobs:
 folder='discreteDomains-results' if name=='query-peptide' else 'discreteDomains-results-'+name
 command=['migration/publish_results.py','--repo-id','shansoround/discrete-domains-results','--state',str(BASE/folder),'--scope',scope,'--prefix',prefix]
 if reports: command.append('--reports-only')
 for attempt in range(1,4):
  child=spawn(command,name)
  status(state='uploading',current=name,attempt=attempt,child_pid=child.pid,model_pid=model.pid if model else None,finished=finished)
  code=child.wait()
  if code==0:break
  if attempt<3:status(state='retry_backoff',current=name,attempt=attempt,returncode=code,finished=finished);time.sleep(60*attempt)
 finished.append(dict(name=name,returncode=code))
 if name=='query-peptide-supplement':
  model=spawn(['migration/publish_models.py','--namespace','shansoround'],'models')
if model:
 status(state='uploading_models',model_pid=model.pid,finished=finished)
 code=model.wait();finished.append(dict(name='models',returncode=code))
status(state='complete' if all(x['returncode']==0 for x in finished) else 'incomplete',finished=finished)
