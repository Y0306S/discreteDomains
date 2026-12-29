import sys,json,pickle,sqlite3,hashlib,time,shutil
from pathlib import Path
import numpy as np
R=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221')
OUT=R/'operations/numerical_recovery_20261221'; B=OUT/'backups'; B.mkdir(exist_ok=True)
recipe=json.loads((R/'rgpe/recipe.json').read_text());sys.path[:0]=[recipe['cpu_upstream'],'/root/data/cys/llmoptimizer_benchmark/tools']
import peptide_local_bo as runner
failed=sorted(p.name.split('.')[0] for p in (R/'dispatch').glob('*.failed.json'))
completed={p.name[:-7] for p in (R/'rgpe/runs').glob('*.tar.gz')}
failed=[t for t in failed if t not in completed]
print('tasks',failed)
records=[]
for task in failed:
 src=R/'rgpe/runs'/task/'runtime.sqlite'; assert src.exists(),(task,src)
 dst=B/(task+'.sqlite');
 if not dst.exists():
  with sqlite3.connect('file:'+str(src)+'?mode=ro',uri=True) as a,sqlite3.connect(str(dst)) as b:
   a.backup(b); assert b.execute('pragma integrity_check').fetchone()[0]=='ok'
 db=sqlite3.connect('file:'+str(src)+'?mode=ro',uri=True);state=runner.storage.get(db,'state');pending=runner.storage.get(db,'pending');db.close();assert pending is None,task
 keep=np.asarray([i for i,row in enumerate(state['rows']) if row['round']<40]) if state['progress']['rounds']>=40 else np.arange(len(state['rows']))
 value=dict(task=task,x=runner.transfer.normalized(state['features'][keep],recipe),score=np.array([state['rows'][i]['score'] for i in keep]),seed=recipe['seed']+state['progress']['events'],fit_round=min(state['progress']['rounds']+1,40),original_rounds=state['progress']['rounds'])
 (OUT/(task+'.input.pkl')).write_bytes(pickle.dumps(value,protocol=4))
 if state.get('rgpe_snapshot'):(OUT/(task+'.snapshot.pkl')).write_bytes(state['rgpe_snapshot'])
 fail=R/'dispatch'/(task+'.failed.json');shutil.copy2(fail,OUT/(task+'.original_failure.json'))
 retry=dict(task=task,at=time.time(),checkpoint_backup=str(dst),amendment=str(R/'code/recovery_v1/manifest.json'),reason='Recover Invalid target marginal predictions using validated Cholesky marginal variance; preserve rows, receipts, budget and frozen policy')
 (R/'dispatch'/(task+'.retry.json')).write_text(json.dumps(retry,indent=2)+'\n')
 fail.unlink()
 records.append(dict(task=task,rounds=int(state['progress']['rounds']),fitpoints=int(len(keep)),snapshot_bytes=len(state.get('rgpe_snapshot',b'')),backup_sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(OUT/'remaining_manifest.json').write_text(json.dumps(dict(at=time.time(),tasks=failed,records=records),indent=2)+'\n')
print(json.dumps(records,indent=2))
