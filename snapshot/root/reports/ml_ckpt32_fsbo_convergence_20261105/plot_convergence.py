"""Plot the exact 120-task campaign using the existing fixed ML score scales."""
import collections,concurrent.futures,csv,hashlib,json,math
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/root/data/cys/baseline/campaigns/ml_ckpt32_fsbo_20261103')
OUT=Path(__file__).resolve().parent
SCALES=Path('/root/reports/ml_convergence_main_methods_20261101/normalization_scales.csv')
csv.field_size_limit(2**30)
def write_csv(path,rows):
 with path.open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def read_task(task):
 key='/'.join(task[k] for k in ['task_type','dataset','algorithm'])
 progress_path=ROOT/'sessions'/key/'progress.json'
 progress=json.loads(progress_path.read_text());trajectory=Path(progress['trajectory'])
 assert trajectory.is_relative_to(ROOT/'outputs')
 rows=[]
 with trajectory.open(newline='') as stream:
  for row in csv.DictReader(stream):
   rows.append({k:row[k] for k in ['iter_idx','perf','best_so_far','evaluation_status','selected_arm','configuration_source']})
 assert [int(r['iter_idx']) for r in rows]==list(range(progress['attempts'])),key
 scores=np.array([float(r['perf']) for r in rows]);best=np.maximum.accumulate(scores)
 success=np.array([r['evaluation_status']=='SUCCESS' for r in rows])
 assert int(success.sum())==progress['successful'] and int((~success).sum())==progress['failed'],key
 assert np.isfinite(scores[success]).all() and np.isneginf(scores[~success]).all(),key
 assert np.allclose(best,[float(r['best_so_far']) for r in rows],rtol=1e-10,atol=1e-10),key
 assert ((scores[success]>=0)&(scores[success]<=1)).all() if task['task_type']=='cls' else (scores[success]<=0).all()
 return key,progress,rows,scores,best,trajectory

def main():
 tasks=json.loads((ROOT/'tasks_120.json').read_text());assert len(tasks)==120
 with SCALES.open() as stream:scales={r['task_id']:r for r in csv.DictReader(stream)}
 with concurrent.futures.ThreadPoolExecutor(6) as executor:loaded=sorted(executor.map(read_task,tasks),key=lambda x:x[0])
 assert len({v[0] for v in loaded})==120
 normalized=np.empty((120,100));observed=np.zeros((120,100),dtype=bool)
 task_rows=[];records=[];states=collections.Counter();sources=collections.Counter();above=below=0
 for i,(key,progress,rows,scores,best,trajectory) in enumerate(loaded):
  lo,hi=float(scales[key]['scale_min']),float(scales[key]['scale_max']);assert hi>lo
  n=len(rows);assert n in [73,100]
  norm=np.clip((best-lo)/(hi-lo),0,1);assert np.isfinite(norm).all() and (np.diff(norm)>=-1e-12).all()
  normalized[i,:n]=norm;normalized[i,n:]=norm[-1];observed[i,:n]=True
  states.update(r['evaluation_status'] for r in rows);sources.update(r['configuration_source'] for r in rows)
  above+=int((scores[np.isfinite(scores)]>hi).sum());below+=int((scores[np.isfinite(scores)]<lo).sum())
  records.append({'task':key,'attempts':n,'successful':progress['successful'],'failed':progress['failed'],'final_normalized':float(norm[-1]),'final_raw_best':float(best[-1]),'trajectory':str(trajectory)})
  for t in range(100):task_rows.append({'task':key,'attempt':t+1,'observed':bool(t<n),'status':rows[t]['evaluation_status'] if t<n else 'NO_NEW_EVALUATION_LAST_INCUMBENT_HELD','measured_perf':float(scores[t]) if t<n else '', 'best_so_far':float(best[min(t,n-1)]),'normalized_best_so_far':float(normalized[i,t])})
 assert states['SUCCESS']==11969 and sum(states.values())==11973
 assert observed.sum()==11973 and sum(r['attempts']==100 for r in records)==119
 cls=np.array([x[0].startswith('cls/') for x in loaded]);complete=observed.all(axis=1)
 groups={'all':np.ones(120,dtype=bool),'classification':cls,'regression':~cls}
 curves={k:normalized[mask].mean(axis=0) for k,mask in groups.items()}
 assert all((np.diff(c)>=-1e-12).all() for c in curves.values())
 common=int(observed.sum(axis=0).tolist().index(119))
 assert common==73 and observed[:,:common].all()
 aggregate=[{'attempt':t+1,'tasks_with_recorded_attempt':int(observed[:,t].sum()),'mean_all120':float(curves['all'][t]),'mean_classification':float(curves['classification'][t]),'mean_regression':float(curves['regression'][t]),'mean_completed119_only':float(normalized[complete,t].mean()),'held_task_count':int((~observed[:,t]).sum())} for t in range(100)]
 write_csv(OUT/'convergence.csv',aggregate);write_csv(OUT/'per_task_curves.csv',task_rows);write_csv(OUT/'task_results.csv',records)
 write_csv(OUT/'normalization_scales.csv',[scales[key] for key,*_ in loaded])
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(12,7.2),facecolor='white')
 colors={'all':'#1764A5','classification':'#D17A17','regression':'#19876D'}
 labels={'all':'All 120 tasks','classification':f'Classification ({int(cls.sum())} tasks)','regression':f'Regression ({int((~cls).sum())} tasks)'}
 for group in ['all','classification','regression']:
  values=curves[group];mask=groups[group];held=not observed[mask].all()
  cut=common if held else 100
  label=f"{labels[group]}   {values[-1]:.3f}"
  ax.plot(np.arange(1,cut+1),values[:cut],color=colors[group],lw=3.2 if group=='all' else 2,label=label)
  if held:ax.plot(np.arange(cut,101),values[cut-1:],color=colors[group],lw=3.2 if group=='all' else 2,ls=(0,(4,2.5)))
  ax.scatter([1,20,50,73,100],values[np.array([1,20,50,73,100])-1],s=24,color=colors[group],zorder=4)
 ymin=max(0,min(.5,math.floor(min(c.min() for c in curves.values())*10)/10-.05))
 ax.set(xlim=(1,100),ylim=(ymin,1.02),xlabel='Evaluation attempts per task',ylabel='Mean normalized best-so-far score (higher is better)')
 ax.set_xticks([1,10,20,30,40,50,60,73,80,90,100]);ax.grid(axis='y',alpha=.22)
 ax.axvline(73,color='#8C929A',alpha=.55,lw=1,ls=':')
 ax.text(74,.98,'One task stopped\nafter attempt 73',transform=ax.get_xaxis_transform(),va='top',fontsize=9.5,color='#5F6368')
 ax.legend(loc='lower right',frameon=False,fontsize=11,title='Last available score',title_fontsize=10)
 fig.suptitle('ML ckpt32 + FSBO · convergence on 120 tasks',fontsize=19,weight='bold',y=.965)
 fig.text(.5,.905,'Seed 1 · 119 tasks reached 100 attempts · volkert/catboost stopped at 73',ha='center',color='#555555')
 fig.text(.5,.055,'Equal task weights; fixed normalization from the earlier ML comparison.\nDashed segments hold one stopped task’s last incumbent; all other tasks use recorded evaluations.',ha='center',fontsize=10,color='#555555')
 fig.subplots_adjust(left=.105,right=.975,top=.85,bottom=.19)
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'convergence_120_tasks.{ext}',dpi=180)
 ax.set_ylim(0,1.02);fig.savefig(OUT/'convergence_120_tasks_full_range.png',dpi=180);plt.close(fig)
 checkpoints={str(t):{k:float(v[t-1]) for k,v in curves.items()} for t in [1,3,10,20,50,73,100]}
 audit={'generated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),'campaign':str(ROOT),'manifest':'tasks_120.json','tasks':120,'classification':int(cls.sum()),'regression':int((~cls).sum()),'complete_tasks':119,'interrupted_tasks':[r for r in records if r['attempts']<100],'attempts':sum(states.values()),'states':dict(states),'proposal_sources':dict(sources),'normalization':'Reuse fixed historical per-task pooled min–max bounds (worst 20% dropped for bounds); clip to [0,1]. New campaign does not alter bounds. Raw classification balanced accuracy; regression negative MSE.','normalization_source':str(SCALES),'normalization_sha256':hashlib.sha256(SCALES.read_bytes()).hexdigest(),'measurements_above_historical_max':above,'measurements_below_historical_min':below,'missing_policy':'Hold last incumbent only for cls/volkert/catboost after 73; dashed plotted sections explicitly marked.','common_observed_attempts':common,'checkpoints':checkpoints,'validation':{'contiguous_attempts':True,'counts_match_progress':True,'stored_incumbents_recomputed':True,'all_curves_monotone':True,'exact_manifest120':True,'complete119_comparison_in_csv':True}}
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
 table='\n'.join(f"| {t} | {checkpoints[str(t)]['all']:.4f} | {checkpoints[str(t)]['classification']:.4f} | {checkpoints[str(t)]['regression']:.4f} |" for t in [1,3,10,20,50,73,100])
 (OUT/'README.md').write_text(f'''# ML ckpt32 + FSBO convergence

Generated {audit['generated_at']}. Exact current 120-task manifest; the 12 tasks excluded earlier are not plotted. Seed 1; {int(cls.sum())} classification and {int((~cls).sum())} regression tasks.

![Convergence](convergence_120_tasks.png)

119 tasks completed 100 attempts. `cls/volkert/catboost` was stopped at 73 successful evaluations. The all-task and classification curves after 73 retain its last incumbent and are dashed. This is an average of the best scores actually available, not a claim that all 120 tasks ran 100 evaluations. The genuine 119-completed-task average is available separately in convergence.csv.

| Attempt | All 120 | Classification | Regression |
|---:|---:|---:|---:|
{table}

Scores use the fixed per-task normalization bounds from the earlier ML comparison. Bounds are based on historical pooled finite measurements, dropping the worst 20% only for choosing bounds. Normalized scores are clipped to [0,1]; {above} new measured evaluations exceed the historical maximum, so normalization can hide improvements beyond that maximum. Classification uses balanced accuracy and regression uses negative MSE before normalization. All tasks have equal weight. Failure/timeout consumes an attempt and retains the incumbent.

There are {sum(states.values()):,} recorded attempts and {states['SUCCESS']:,} successful evaluations. This is a single-seed descriptive plot. No confidence interval over random seeds is implied. Audit checks reproduce recorded incumbents, verify contiguous attempts and counts, and confirm monotonicity. PNG, PDF, SVG, full-range PNG, task-level data and the source code are included.

Peptide RGPE shutdown records are saved in the two *.rgpe_stop.json files. All 42 optimization worker trees, both dispatchers and four dedicated CUDA services were targeted; previously committed ledgers and task data are preserved. Interrupted events are not assigned fabricated outcomes.
''')
 print(json.dumps({'output':str(OUT),'counts':{k:audit[k] for k in ['tasks','classification','regression','attempts','states','measurements_above_historical_max']},'checkpoints':checkpoints},indent=2))
if __name__=='__main__':main()
