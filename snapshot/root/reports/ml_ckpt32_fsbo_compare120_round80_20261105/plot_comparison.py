"""Recalculate ten-method normalization on the matched 120 tasks, rounds 1–80."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import collections,csv,hashlib,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
OLD=Path('/root/reports/ml_convergence_main_methods_20261101')
NEW=Path('/root/reports/ml_ckpt32_fsbo_convergence_20261105')
MANIFEST=Path('/root/data/cys/baseline/campaigns/ml_ckpt32_fsbo_20261103/tasks_120.json')
METHODS=['ckpt32_fsbo','ckpt32_rgpe','fsbo_minmax','rgpe','tpe','bora','bolt_ml','tosfit','lolbo','semanticopt']
LABELS={'ckpt32_fsbo':'ckpt32 + FSBO','ckpt32_rgpe':'ckpt32 + RGPE','fsbo_minmax':'FSBO','rgpe':'RGPE','tpe':'TPE','bora':'BORA','bolt_ml':'BOLT','tosfit':'ToSFiT','lolbo':'LOLBO','semanticopt':'SemanticOPT'}
COLORS={'ckpt32_fsbo':'#D52E3F','ckpt32_rgpe':'#1764A5','fsbo_minmax':'#A77900','rgpe':'#444444','tpe':'#008C69','bora':'#B96CA4','bolt_ml':'#7654AF','tosfit':'#98633F','lolbo':'#E69500','semanticopt':'#26A5B7'}
STYLES={'ckpt32_fsbo':'-','ckpt32_rgpe':'-','fsbo_minmax':'-','rgpe':':','tpe':'--','bora':'-.','bolt_ml':'-','tosfit':':','lolbo':'--','semanticopt':'-.'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(path,rows):
 with path.open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
 tasks=json.loads(MANIFEST.read_text());keys=sorted('/'.join(t[k] for k in ['task_type','dataset','algorithm']) for t in tasks)
 assert len(keys)==len(set(keys))==120
 lookup={key:i for i,key in enumerate(keys)};mlookup={m:i for i,m in enumerate(METHODS)}
 shape=(10,120,80);measured=np.full(shape,np.nan);stored_best=np.full(shape,np.nan)
 statuses=np.full(shape,'UNRECORDED',dtype=object);observed=np.zeros(shape,dtype=bool)
 with (OLD/'per_task_curves.csv').open() as stream:
  for row in csv.DictReader(stream):
   if row['method'] not in mlookup or row['task_id'] not in lookup or int(row['attempt'])>80:continue
   i,k,t=mlookup[row['method']],lookup[row['task_id']],int(row['attempt'])-1
   assert not observed[i,k,t]
   measured[i,k,t]=float(row['measured_perf']);stored_best[i,k,t]=float(row['best_so_far']);statuses[i,k,t]=row['status'];observed[i,k,t]=True
 with (NEW/'per_task_curves.csv').open() as stream:
  for row in csv.DictReader(stream):
   if row['task'] not in lookup or int(row['attempt'])>80:continue
   k,t=lookup[row['task']],int(row['attempt'])-1
   if row['observed']=='True':
    assert not observed[0,k,t]
    measured[0,k,t]=float(row['measured_perf']);stored_best[0,k,t]=float(row['best_so_far']);statuses[0,k,t]=row['status'];observed[0,k,t]=True
 assert observed[1:].all()
 expected=np.ones(shape,dtype=bool);expected[0,lookup['cls/volkert/catboost'],73:]=False
 assert np.array_equal(observed,expected)
 success=(statuses=='SUCCESS');assert np.isfinite(measured[success]).all()
 assert np.isneginf(measured[observed&~success]).all()
 best=np.maximum.accumulate(np.where(observed,measured,-np.inf),axis=2)
 assert np.allclose(best[observed],stored_best[observed],rtol=1e-10,atol=1e-10)
 normalized=np.empty(shape);scales=[]
 for k,key in enumerate(keys):
  pool=np.sort(measured[:,k,:][np.isfinite(measured[:,k,:])]);drop=math.floor(.2*len(pool));lo,hi=float(pool[drop]),float(pool[-1])
  assert hi>lo
  normalized[:,k,:]=np.clip((best[:,k,:]-lo)/(hi-lo),0,1)
  # Independent scalar reconstruction of every plotted task value.
  direct=np.array([[min(1.,max(0.,(float(value)-lo)/(hi-lo))) for value in curve] for curve in best[:,k,:]])
  assert np.allclose(normalized[:,k,:],direct,atol=1e-12,rtol=0)
  scales.append({'task_id':key,'pool_size':len(pool),'dropped_for_bounds':drop,'scale_min':lo,'scale_max':hi,'pool_methods':10,'max_round':80})
 assert np.isfinite(normalized).all() and (np.diff(normalized,axis=2)>=-1e-12).all()
 cls=np.array([k.startswith('cls/') for k in keys]);masks={'all':np.ones(120,dtype=bool),'classification':cls,'regression':~cls}
 curves={group:normalized[:,mask,:].mean(axis=1) for group,mask in masks.items()}
 final=[];aggregate=[];points=[]
 complete_mask=np.array([k!='cls/volkert/catboost' for k in keys])
 for i,m in enumerate(METHODS):
  counts=collections.Counter(statuses[i][observed[i]].tolist())
  final.append({'method':m,'label':LABELS[m],'tasks':120,'round':80,'mean_normalized_score':float(curves['all'][i,-1]),'classification_score':float(curves['classification'][i,-1]),'regression_score':float(curves['regression'][i,-1]),'recorded_attempts':int(observed[i].sum()),'held_task_count_at80':int((~observed[i,:,-1]).sum()),'successful':counts['SUCCESS'],'timeouts':counts['TIMEOUT'],'failures':counts['FAILED']+counts['ERROR'],'matched119_score_same_scales':float(normalized[i,complete_mask,-1].mean())})
  for t in range(80):aggregate.append({'method':m,'label':LABELS[m],'round':t+1,'tasks':120,'mean_normalized_score':float(curves['all'][i,t]),'classification_score':float(curves['classification'][i,t]),'regression_score':float(curves['regression'][i,t]),'tasks_with_recorded_round':int(observed[i,:,t].sum())})
  for k,key in enumerate(keys):
   for t in range(80):points.append({'method':m,'task_id':key,'round':t+1,'observed':bool(observed[i,k,t]),'status':str(statuses[i,k,t]),'measured_perf':float(measured[i,k,t]) if observed[i,k,t] else '', 'best_so_far':float(best[i,k,t]),'normalized_best_so_far':float(normalized[i,k,t])})
 final.sort(key=lambda r:-r['mean_normalized_score'])
 for rank,row in enumerate(final,1):row['rank_at80']=rank
 write_csv(OUT/'final_scores_round80.csv',final);write_csv(OUT/'convergence.csv',aggregate);write_csv(OUT/'per_task_curves.csv',points);write_csv(OUT/'normalization_scales.csv',scales)
 np.savez_compressed(OUT/'curves.npz',methods=np.array(METHODS),tasks=np.array(keys),measured=measured,observed=observed,best=best,normalized=normalized)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 def panel(ax,group,legend=False):
  order=[mlookup[r['method']] for r in final]
  for i in reversed(order):
   m=METHODS[i];values=curves[group][i];label=f"{LABELS[m]}  {values[-1]:.4f}";weight=3.5 if i==0 else 2
   if i==0 and group!='regression':
    ax.plot(np.arange(1,74),values[:73],lw=weight,color=COLORS[m],label=label,zorder=10)
    ax.plot(np.arange(73,81),values[72:],lw=weight,color=COLORS[m],ls='--',zorder=10)
   else:ax.plot(np.arange(1,81),values,lw=weight,color=COLORS[m],ls=STYLES[m],label=label,zorder=10 if i==0 else 3)
  ax.set(xlim=(1,80),ylim=(.5,1.01),xlabel='Evaluation attempts per task',ylabel='Mean normalized best-so-far score')
  ax.set_xticks([1,10,20,30,40,50,60,70,80]);ax.grid(axis='y',alpha=.2)
  if legend:
   handles,labels=ax.get_legend_handles_labels();ax.legend(handles[::-1],labels[::-1],loc='center left',bbox_to_anchor=(1.02,.5),frameon=False,title='Score at round 80',fontsize=10.5,title_fontsize=11)
  return ax
 fig,ax=plt.subplots(figsize=(14.5,7.5),facecolor='white');panel(ax,'all',legend=True)
 ax.axvline(73,color='#777777',alpha=.35,lw=1,ls=':')
 fig.suptitle('ML convergence · 120 matched tasks · first 80 rounds',fontsize=19,weight='bold',y=.96)
 fig.text(.5,.902,'ckpt32 + FSBO added to the nine-method comparison · seed 1 · 78 classification + 42 regression tasks',ha='center',fontsize=11,color='#555555')
 fig.text(.5,.055,'Normalization recalculated jointly across these 10 methods using actual evaluations in rounds 1–80.\nWorst 20% dropped for scale bounds; equal task weights. Red dashed segment holds volkert/catboost at its round-73 incumbent.',ha='center',fontsize=10,color='#555555')
 fig.subplots_adjust(left=.08,right=.735,top=.84,bottom=.18)
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'comparison_120_tasks_round80.{ext}',dpi=180)
 ax.set_ylim(0,1.01);fig.savefig(OUT/'comparison_120_tasks_round80_full_range.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(14,6.8),facecolor='white')
 for axis,group,title in zip(axes,['classification','regression'],['Classification · 78 tasks','Regression · 42 tasks']):panel(axis,group);axis.set_title(title)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles[::-1],[LABELS[METHODS[mlookup[r['method']]]] for r in final],loc='lower center',bbox_to_anchor=(.5,.06),ncol=5,frameon=False,fontsize=9.5)
 fig.suptitle('ML convergence by task type · same recalculated scales',fontsize=18,y=.97)
 fig.text(.5,.025,'120 matched tasks · seed 1 · one stopped classification task retains its round-73 incumbent after round 73.',ha='center',fontsize=9.5,color='#555555')
 fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.25,wspace=.23)
 for ext in ['png','pdf']:fig.savefig(OUT/f'comparison_by_task_type.{ext}',dpi=180)
 plt.close(fig)
 old_scales={r['task_id']:r for r in csv.DictReader((OLD/'normalization_scales.csv').open())}
 changed=sum(not(math.isclose(float(old_scales[s['task_id']]['scale_min']),s['scale_min'],rel_tol=0,abs_tol=1e-12) and math.isclose(float(old_scales[s['task_id']]['scale_max']),s['scale_max'],rel_tol=0,abs_tol=1e-12)) for s in scales)
 audit={'generated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),'methods':METHODS,'display_labels':LABELS,'task_count':120,'task_ids':keys,'classification':int(cls.sum()),'regression':int((~cls).sum()),'rounds':80,'seed':1,'normalization':'For each task pool actual finite measured values in rounds 1–80 from exactly the 10 plotted methods. Lower bound = sorted_pool[floor(0.2*N)], upper bound = max(pool). Clip each normalized incumbent to [0,1]. Equal task weights. No observations from rounds 81–100 enter bounds. No carried values enter bounds.','changed_scales_vs_previous_fixed_bounds':changed,'stopped_task':'cls/volkert/catboost','missing_policy':'Seven unrecorded rounds 74–80 retain the round-73 incumbent for ckpt32_fsbo only, explicitly dashed. No evaluations imputed.','historical_snapshot_generated_at':json.loads((OLD/'audit.json').read_text())['snapshot_generated_at'],'source_hashes':{str(p):sha(p) for p in [MANIFEST,OLD/'per_task_curves.csv',NEW/'per_task_curves.csv']},'validation':{'matched120_for_every_method':True,'contiguous80_for_baselines':True,'missing_exactly7_rounds_on_one_new_task':True,'failure_policy_verified':True,'stored_raw_incumbents_reproduced':True,'normalized_points_checked_independently':int(normalized.size),'all_curves_monotone':True,'normalization_recalculated':True},'final_scores':final,'caveats':['Single seed; historical baseline snapshots, not reruns.','ToSFiT retains its recorded mixed schedule.','Historical checkpoint training-lineage and differing timeout policies remain limitations.','Scores differ from the preceding single-method plot because the normalization pool and horizon changed.']}
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
 table='\n'.join(f"| {r['rank_at80']} | {r['label']} | {r['mean_normalized_score']:.4f} | {r['classification_score']:.4f} | {r['regression_score']:.4f} |" for r in final)
 (OUT/'README.md').write_text(f'''# Matched ML comparison: 120 tasks, 80 rounds

Generated {audit['generated_at']}. The exact `tasks_120.json` cohort is used for every method: 78 classification and 42 regression tasks. This adds ckpt32 + FSBO to the prior nine main methods; FSBO denotes the standalone minmax variant.

![Comparison](comparison_120_tasks_round80.png)

| Rank | Method | Mean normalized score at 80 | Classification | Regression |
|---:|---|---:|---:|---:|
{table}

Normalization is **recomputed**, including the new ckpt32 + FSBO run. For each task, pool all actual finite measured performances from the ten displayed methods in rounds 1–80. Sort the pool, discard floor(20% of its size) of the worst values when choosing bounds, use the first remaining score and the maximum as the lower/upper bounds, and clip normalized incumbents to [0,1]. These bounds are fixed across rounds 1–80 and shared by every method. Failures and timeouts consume rounds and retain the incumbent; they contribute no finite measurement to the pool. Classification performance is balanced accuracy; regression is negative MSE. Each task has equal weight. {changed}/120 task scales differ from the previous fixed historical scales.

All nine baseline methods have 80 real recorded rounds for all 120 tasks. The new method has 80 rounds on 119 tasks and 73 on `cls/volkert/catboost`. Its round-73 incumbent is held for rounds 74–80 on this one task, and the aggregate curve is dashed over this interval. Those seven unrecorded evaluations are excluded from the normalization pool. The per-task CSV marks them UNRECORDED. The final-score CSV also includes a 119-completed-task mean using the same scales for sensitivity analysis.

The baseline data are the audited historical snapshot generated {audit['historical_snapshot_generated_at']}; no experiments were rerun. ToSFiT's recorded schedule changes and historical checkpoint lineage/timeout-policy differences remain limitations. This is descriptive, single-seed analysis. No confidence interval over seeds is implied. A full-range plot and classification/regression panels are included alongside PDF, SVG, CSV, NPZ and the reproducible script.

The build checks the exact shared manifest, observed coverage, statuses, reconstructed incumbents, monotonicity and all 96,000 normalized task values independently. Source hashes and audit details are in audit.json.
''')
 print(json.dumps({'output':str(OUT),'changed_scales':changed,'final_scores':final,'validation':audit['validation']},indent=2))
if __name__=='__main__':main()
