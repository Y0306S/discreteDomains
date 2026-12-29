import os,sys,json,signal,time
from pathlib import Path
r=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221');sys.path.insert(0,str(r/'code'))
from runtime import load,alive,atomic,spawn,PY
host=sys.argv[1]
record=r/'services'/('dispatcher_'+host+'.process.json');old=load(record)
if alive(old):
 assert '--host' in old['command'] and old['command'][-1]==host
 os.kill(old['pid'],signal.SIGTERM)
 for i in range(50):
  if not alive(old):break
  time.sleep(.1)
 else:raise RuntimeError('Old dispatcher did not exit')
new=spawn('dispatcher_'+host,[PY,'-u',str(r/'code/recovery_v1/recovery_dispatch.py'),'--host',host]);print(json.dumps(new))
