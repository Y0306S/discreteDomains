"""Compare current ORPO evaluations with fixed historical ML normalization."""
from pathlib import Path
import csv,json,hashlib,collections,time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

ROOT=Path('/root/data/cys/baseline/campaigns/ml_orpo_fsbo120_20261109')
OUT=Path(__file__).resolve().parent
BASE=Path('/root/reports/ml_convergence_main_methods_20261101')
CKPT=Path('/root/reports/ml_ckpt32_fsbo_convergence_20261105/per_task_curves.csv')
csv.field_size_limit(2**28)
LABELS={'orpo_fsbo':'ORPO + FSBO','orpo_rl_fsbo':'ORPO+RL + FSBO','ckpt32_fsbo':'ckpt32 + FSBO','ckpt32_rgpe':'ckpt32 + RGPE','rgpe':'RGPE','lolbo':'LOLBO','tpe':'TPE','bora':'BORA','tosfit':'ToSFiT','fsbo_minmax':'FSBO','bolt_ml':'BOLT','semanticopt':'SemanticOPT'}
COLORS={'orpo_fsbo':'#D43D62','orpo_rl_fsbo':'#2E2585','ckpt32_fsbo':'#882255','ckpt32_rgpe':'#D55E00','rgpe':'#555555','lolbo':'#E69F00','tpe':'#0072B2','bora':'#CC79A7','tosfit':'#9C7425','fsbo_minmax':'#009E73','bolt_ml':'#7040B6','semanticopt':'#00A6BF'}
def write_csv(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 tasks=json.loads((ROOT/'tasks_120.json').read_text());keys=sorted('/'.join(t[k] for k in ['task_type','dataset','algorithm']) for t in tasks)
 assert len(keys)==len(set(keys))==120
 scales={r['task_id']:(float(r['scale_min']),float(r['scale_max'])) for r in csv.DictReader((BASE/'normalization_scales.csv').open())}
 cls=np.array([k.startswith('cls/') for k in keys]);assert cls.sum()==78
 with np.load(BASE/'per_task_curves.npz',allow_pickle=False) as d:
  order=[list(d['task_ids']).index(k) for k in keys];methods=list(d['methods']);scores={m:d['normalized'][j,order,:80].copy() for j,m in enumerate(methods)}
  raw={m:np.maximum.accumulate(d['measured'][j,order,:80],axis=1) for j,m in enumerate(methods)}
 observed={m:np.ones((120,80),dtype=bool) for m in methods}
 provenance=[];stage_audits={};states={}
 for stage,method in [('orpo','orpo_fsbo'),('orpo_rl','orpo_rl_fsbo')]:
  scores[method]=np.full((120,80),np.nan);raw[method]=np.full((120,80),np.nan);observed[method]=np.zeros((120,80),dtype=bool)
  status=collections.Counter();source=collections.Counter();arms=collections.Counter();failures=[]
  for i,k in enumerate(keys):
   p=ROOT/stage/'sessions'/k/'progress.json'
   if not p.exists():continue
   progress=json.loads(p.read_text());trajectory=Path(progress['trajectory']);committed=min(80,progress['attempts']);rows=[]
   if not trajectory.exists():continue
   with trajectory.open() as stream:
    for j,row in enumerate(csv.DictReader(stream)):
     if j>=committed:break
     rows.append(row)
   n=len(rows);assert n==committed,(stage,k,n,committed)
   assert [int(r['iter_idx']) for r in rows]==list(range(n)),(stage,k)
   if not n:continue
   measured=np.array([float(r['perf']) for r in rows]);best=np.maximum.accumulate(measured)
   assert not np.isnan(measured).any() and not np.isposinf(measured).any()
   np.testing.assert_allclose(best,[float(r['best_so_far']) for r in rows],rtol=1e-10,atol=1e-10)
   lo,hi=scales[k];normalized=np.clip((best-lo)/(hi-lo),0,1)
   scores[method][i,:n]=normalized;raw[method][i,:n]=best;observed[method][i,:n]=True
   status.update(r.get('evaluation_status','UNKNOWN') for r in rows);source.update(r.get('configuration_source','UNKNOWN') for r in rows);arms.update(r.get('selected_arm','UNKNOWN') for r in rows)
   bad=sum(r.get('evaluation_status')!='SUCCESS' for r in rows)
   if bad:failures.append(dict(task=k,attempts=n,failed=bad,successful=n-bad))
   provenance.append(dict(method=method,task=k,committed_used=n,retained_attempts=progress['attempts'],trajectory=str(trajectory)))
  stage_audits[method]=dict(statuses=dict(status),proposal_sources=dict(source),selected_arms=dict(arms),tasks_with_failures=failures)
 # Historical ckpt32+FSBO had one stopped task at73; retain explicit observation mask.
 method='ckpt32_fsbo';scores[method]=np.full((120,80),np.nan);raw[method]=np.full((120,80),np.nan);observed[method]=np.zeros((120,80),dtype=bool)
 index={k:i for i,k in enumerate(keys)}
 for row in csv.DictReader(CKPT.open()):
  if row['task'] not in index or int(row['attempt'])>80:continue
  i=index[row['task']];j=int(row['attempt'])-1
  scores[method][i,j]=float(row['normalized_best_so_far']);raw[method][i,j]=float(row['best_so_far']);observed[method][i,j]=row['observed']=='True'
 assert np.isfinite(scores['orpo_fsbo']).all() and observed['orpo_fsbo'].all()
 for m in methods+['orpo_fsbo','ckpt32_fsbo']:
  assert np.isfinite(scores[m]).all();assert (np.diff(scores[m],axis=1)>=-1e-12).all()
 ranked=methods+['orpo_fsbo','ckpt32_fsbo'];summary=[];curves=[];pairwise=[]
 for m in ranked:
  a=scores[m];c=a.mean(axis=0)
  summary.append(dict(method=m,label=LABELS[m],tasks=120,score10=c[9],score20=c[19],score40=c[39],score80=c[79],mean_rounds1_80=c.mean(),classification80=a[cls,79].mean(),regression80=a[~cls,79].mean(),observed_round80=int(observed[m][:,79].sum())))
  for t in range(80):curves.append(dict(method=m,round=t+1,mean_score=c[t],observed_tasks=int(observed[m][:,t].sum())))
  if m!='orpo_fsbo':
   diff=raw['orpo_fsbo'][:,79]-raw[m][:,79]
   wins=int((diff>1e-12).sum());losses=int((diff< -1e-12).sum())
   pairwise.append(dict(other=LABELS[m],orpo_wins=wins,other_wins=losses,ties=120-wins-losses,normalized_gap=float((scores['orpo_fsbo'][:,79]-a[:,79]).mean())))
 summary.sort(key=lambda v:-v['score80']);write_csv('round80_comparison.csv',summary);write_csv('curves.csv',curves);write_csv('orpo_head_to_head.csv',pairwise);write_csv('source_trajectories.csv',provenance)
 # RL interim comparisons always use precisely the same completed task subset.
 mask=observed['orpo_rl_fsbo'][:,79];interim=[]
 for m in ranked+['orpo_rl_fsbo']:
  if mask.any():interim.append(dict(method=LABELS[m],completed_tasks=int(mask.sum()),score80=float(scores[m][mask,79].mean()),mean_rounds1_80=float(scores[m][mask].mean())))
 interim.sort(key=lambda v:-v['score80']);write_csv('rl_completed_subset.csv',interim)
 np.savez_compressed(OUT/'per_task_snapshot.npz',task_ids=np.array(keys),methods=np.array(ranked+['orpo_rl_fsbo']),normalized=np.array([scores[m] for m in ranked+['orpo_rl_fsbo']]),raw_incumbents=np.array([raw[m] for m in ranked+['orpo_rl_fsbo']]),observed=np.array([observed[m] for m in ranked+['orpo_rl_fsbo']]))
 # Secondary exact-observation comparison excludes the stopped historical task.
 common=np.logical_and.reduce([observed[m].all(axis=1) for m in ranked]);sensitivity={LABELS[m]:float(scores[m][common,79].mean()) for m in ranked}
 plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(12.8,7.4));x=np.arange(1,81);dense=np.linspace(1,80,1265)
 for m in ranked:
  values=scores[m].mean(axis=0);label=f'{LABELS[m]}  {values[-1]:.3f}'
  if m=='ckpt32_fsbo':label+=' *'
  ax.plot(dense,PchipInterpolator(x,values)(dense),color=COLORS[m],ls=':' if m in ['tpe','lolbo'] else '-',lw=3.2 if m=='orpo_fsbo' else 1.8,label=label)
 ax.set(xlim=(1,80),ylim=(.5,1.01),xlabel='Evaluation attempts per task',ylabel='Mean normalized best-so-far score (higher is better)');ax.grid(axis='y',alpha=.2)
 ax.legend(loc='lower right',ncol=3,frameon=False,fontsize=9)
 fig.suptitle('ML convergence · ORPO + FSBO',fontsize=18,weight='bold');fig.text(.5,.91,'Same fixed 120 tasks · 78 classification + 42 regression · seed 1 · first 80 rounds',ha='center')
 fig.text(.5,.035,'Fixed historical normalization; equal task weights. Smooth joins preserve observed values.\n* ckpt32+FSBO holds one stopped task after round 73. Timeout policies differ across historical runs.',ha='center',fontsize=9)
 fig.subplots_adjust(top=.86,bottom=.17,left=.09,right=.98)
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'convergence.{ext}',dpi=180)
 plt.close(fig)
 audit=dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),tasks=120,classification=78,regression=42,rounds=80,normalization_source=str(BASE/'normalization_scales.csv'),normalization_sha256=sha(BASE/'normalization_scales.csv'),baseline_snapshot_sha256=sha(BASE/'per_task_curves.npz'),task_manifest_sha256=sha(ROOT/'tasks_120.json'),normalization='Fixed historical pooled minmax bounds after dropping worst20% for bounds; clip0..1; best-so-far then equal task mean.',scope='Original campaign120, not older plot120 with79cls+41rgs.',rl_completed_subset_tasks=[k for k,b in zip(keys,mask) if b],stage_audits=stage_audits,ranking_round80=summary,interim_rl=interim,common119_count=int(common.sum()),common119_scores=sensitivity,limitations=['Single seed; descriptive comparison, not a significance claim.','Current evaluation timeout600s; historical methods have different timeouts, initialization and adapters.','No imputation for RL unfinished tasks; interim comparison only common completed subset.','Historical ckpt32+FSBO holds volkert/catboost after73; separate119task observed-only scores included.','Fixed clipping can hide scores beyond historical maximum.'])
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 lines=['# ML ORPO convergence comparison','',f"Generated {audit['generated_at']}. Same fixed120 tasks, first80 attempts, existing fixed normalization. Higher is better.",'','| Method | Round20 | Round80 | Mean rounds1–80 |','|---|---:|---:|---:|']
 lines += [f"| {v['label']} | {v['score20']:.4f} | {v['score80']:.4f} | {v['mean_rounds1_80']:.4f} |" for v in summary]
 lines+=['','![Convergence](convergence.png)','',f"ORPO+RL interim table uses only its {int(mask.sum())} completed tasks; see rl_completed_subset.csv.",'']+audit['limitations']
 (OUT/'README.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(round80=summary,rl_interim=interim,stage_audits=stage_audits),indent=2))
if __name__=='__main__':main()
