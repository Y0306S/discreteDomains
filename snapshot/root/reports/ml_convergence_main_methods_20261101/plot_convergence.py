"""Plot the requested nine ML methods with the audited, fixed score scales."""
from collections import Counter,defaultdict
import csv,hashlib,json,math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent
SOURCE=Path('/root/reports/ml_convergence_20261023_no_rlv14_fsbo')
METHODS=['ckpt32_rgpe','rgpe','lolbo','tpe','bora','tosfit','fsbo_minmax','bolt_ml','semanticopt']
LABELS=dict(ckpt32_rgpe='ckpt32 LLM + RGPE',rgpe='RGPE',lolbo='LOLBO',tpe='TPE',bora='BORA',
            tosfit='ToSFiT',fsbo_minmax='FSBO',bolt_ml='BOLT',semanticopt='SemanticOPT')
COLORS=dict(ckpt32_rgpe='#0072B2',rgpe='#555555',lolbo='#E69F00',tpe='#009E73',bora='#CC79A7',
            tosfit='#9C6B30',fsbo_minmax='#D55E00',bolt_ml='#6A51A3',semanticopt='#36A6BD')
STYLES=dict(ckpt32_rgpe='-',rgpe=':',lolbo='--',tpe='--',bora='-',tosfit='-.',
            fsbo_minmax='-',bolt_ml='-',semanticopt='-')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    audit=json.loads((SOURCE/'audit.json').read_text());keys=sorted(audit['tasks'])
    assert len(keys)==len(set(keys))==132 and audit['seed']==1
    assert set(METHODS)<=set(audit['methods'])
    classes=np.array([k.startswith('cls/') for k in keys]);assert classes.sum()==90
    with (SOURCE/'normalized_task_curves.csv').open() as f:all_rows=list(csv.DictReader(f))
    groups=defaultdict(list);pools=defaultdict(list)
    for row in all_rows:
        groups[(row['method'],row['task_id'])].append(row)
        value=float(row['measured_perf'])
        if math.isfinite(value):pools[row['task_id']].append(value)
    with (SOURCE/'normalization_scales.csv').open() as f:scales={r['task_id']:r for r in csv.DictReader(f)}
    # Reconstruct all fixed normalization bounds from the original 15-method pool.
    for key in keys:
        pool=sorted(pools[key]);drop=math.floor(.2*len(pool));scale=scales[key]
        assert len(pool)==int(scale['pool_size']) and drop==int(scale['n_dropped_for_scale'])
        assert math.isclose(pool[drop],float(scale['scale_min']),abs_tol=1e-12)
        assert math.isclose(pool[-1],float(scale['scale_max']),abs_tol=1e-12)
    measured=np.empty((len(METHODS),132,100));norm=np.empty_like(measured);statuses={};selected=[]
    for i,method in enumerate(METHODS):
        counts=Counter()
        for k,key in enumerate(keys):
            rows=sorted(groups[(method,key)],key=lambda r:int(r['trial']))
            assert [int(r['trial']) for r in rows]==list(range(1,101))
            values=np.array([float(r['measured_perf']) for r in rows]);states=[r['evaluation_status'] for r in rows]
            success=np.array([s=='SUCCESS' for s in states]);assert set(states)<={'SUCCESS','TIMEOUT','FAILED','ERROR'}
            assert np.isfinite(values[success]).all() and np.isneginf(values[~success]).all()
            raw_best=np.maximum.accumulate(values);stored=np.array([float(r['best_so_far']) for r in rows])
            assert np.allclose(raw_best,stored,atol=1e-12,rtol=1e-12)
            lo,hi=float(scales[key]['scale_min']),float(scales[key]['scale_max']);assert hi>lo
            normalized=np.clip((raw_best-lo)/(hi-lo),0,1)
            assert np.allclose(normalized,[float(r['normalized_best_so_far']) for r in rows],atol=1e-12,rtol=0)
            assert np.isfinite(normalized).all() and np.all(np.diff(normalized)>=-1e-12)
            measured[i,k]=values;norm[i,k]=normalized;counts.update(states)
            for t,row in enumerate(rows):selected.append(dict(method=method,label=LABELS[method],task_id=key,
                attempt=t+1,status=states[t],measured_perf=values[t],best_so_far=raw_best[t],
                normalized_best_so_far=normalized[t]))
        statuses[method]=dict(counts)
    with (SOURCE/'convergence_by_trial.csv').open() as f:prior=list(csv.DictReader(f))
    curves={m:dict(all=norm[i].mean(axis=0),classification=norm[i,classes].mean(axis=0),
                  regression=norm[i,~classes].mean(axis=0)) for i,m in enumerate(METHODS)}
    checked=0
    for method in METHODS:
        rows=sorted((r for r in prior if r['method']==method),key=lambda r:int(r['trial']))
        assert len(rows)==100
        for field,prior_field in [('all','mean_norm'),('classification','mean_cls_norm'),('regression','mean_rgs_norm')]:
            assert np.allclose(curves[method][field],[float(r[prior_field]) for r in rows],atol=1e-12,rtol=0)
            checked+=100
    aggregate=[dict(method=m,label=LABELS[m],attempt=t+1,tasks=132,
        mean_score=curves[m]['all'][t],classification_score=curves[m]['classification'][t],
        regression_score=curves[m]['regression'][t]) for m in METHODS for t in range(100)]
    final=[dict(method=m,label=LABELS[m],tasks=132,attempts=13200,mean_score_at100=curves[m]['all'][-1],
        classification_score_at100=curves[m]['classification'][-1],
        regression_score_at100=curves[m]['regression'][-1],
        success=statuses[m].get('SUCCESS',0),timeout=statuses[m].get('TIMEOUT',0),
        failed=statuses[m].get('FAILED',0)+statuses[m].get('ERROR',0)) for m in METHODS]
    final.sort(key=lambda r:-r['mean_score_at100'])
    write_csv(OUT/'convergence.csv',aggregate);write_csv(OUT/'final_scores.csv',final)
    write_csv(OUT/'per_task_curves.csv',selected);write_csv(OUT/'normalization_scales.csv',[scales[k] for k in keys])
    np.savez_compressed(OUT/'per_task_curves.npz',task_ids=np.asarray(keys),methods=np.asarray(METHODS),
                        normalized=norm,measured=measured)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    def panel(ax,field,title,rounds=100,legend=True):
        for method in METHODS:
            ax.step(np.arange(1,rounds+1),curves[method][field][:rounds],where='post',
                color=COLORS[method],linestyle=STYLES[method],
                linewidth=2.8 if method=='ckpt32_rgpe' else 2.25,
                label=f'{LABELS[method]}  {curves[method][field][rounds-1]:.3f}')
        ax.set(xlim=(1,rounds),ylim=(.5,1),xlabel='Evaluation attempts per task',
               ylabel='Mean normalized best-so-far score',title=title)
        ax.set_xticks([v for v in [1,10,20,40,60,80,100] if v<=rounds]);ax.set_yticks(np.arange(.5,1.01,.1))
        ax.grid(axis='y',alpha=.2)
        if legend:ax.legend(loc='lower right',ncol=2,frameon=False,fontsize=10,
                            title=f'Score at attempt {rounds}',title_fontsize=10)
    for rounds in [100,80]:
        fig,ax=plt.subplots(figsize=(12.8,7.5),facecolor='white');panel(ax,'all','',rounds)
        fig.suptitle('ML convergence · main methods',fontsize=20,weight='bold',y=.965)
        fig.text(.5,.905,'Same 132 tasks · 90 classification + 42 regression · seed 1',ha='center',color='#555555')
        fig.text(.5,.04,'Fixed audited pooled min–max scales (worst 20% dropped for bounds); equal task weights.\n'
                 'Values below 0.5 are outside the view. FSBO denotes the minmax variant.',
                 ha='center',fontsize=9.5,color='#555555')
        fig.subplots_adjust(left=.10,right=.975,top=.85,bottom=.17)
        stem='ml_convergence_main_methods_y05'+('' if rounds==100 else '_round80')
        for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{stem}.{ext}',dpi=200)
        plt.close(fig)
    fig=plt.figure(figsize=(13.5,10));grid=fig.add_gridspec(2,2,height_ratios=[1.3,1],hspace=.36,wspace=.22)
    panel(fig.add_subplot(grid[0,:]),'all','All 132 tasks')
    panel(fig.add_subplot(grid[1,0]),'classification','Classification · 90 tasks',legend=False)
    panel(fig.add_subplot(grid[1,1]),'regression','Regression · 42 tasks',legend=False)
    fig.suptitle('ML convergence · main methods',fontsize=19,weight='bold',y=.98)
    fig.text(.5,.94,'Seed 1 · fixed audited normalization · y-axis 0.5–1.0',ha='center',color='#555555')
    fig.text(.5,.025,'Equal task weights. FSBO = FSBO minmax. ToSFiT retains its recorded mixed schedule.',
             ha='center',fontsize=10,color='#555555');fig.subplots_adjust(left=.08,right=.98,top=.89,bottom=.09)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'ml_convergence_by_task_type_y05.{ext}',dpi=200)
    plt.close(fig)
    metadata=dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        tasks=keys,methods=METHODS,display_labels=LABELS,task_count=132,classification=90,regression=42,
        attempts_per_task=100,seed=1,ylim=[.5,1],snapshot_generated_at=audit['generated_at'],
        normalization='Preserved original audited 15-method pooled bounds: drop floor(20% finite measurements) lowest for scale bounds; clip normalized incumbents to [0,1]',
        selection_does_not_renormalize=True,weighting='Equal task weight',
        failure_policy='Failure/timeout consumes an attempt and retains incumbent; zero normalized score before first success',
        tosfit_caveat=audit['tosfit_recipe'],lineage_caveat='Historical ckpt32 training lineage and differing timeout policies remain inherited limitations',
        source_snapshot=str(SOURCE),method_status_counts=statuses,
        validation=dict(passed=True,all_selected_methods_full132_tasks_100_attempts=True,
            all132_normalization_bounds_reconstructed=True,raw_incumbents_recomputed=True,
            normalized_task_points_reproduced=int(norm.size),prior_aggregate_points_reproduced=checked,
            all_curves_monotone=True,no_padding=True,fsbo_original_excluded=True),
        input_sha256={str(SOURCE/n):sha(SOURCE/n) for n in ['audit.json','normalized_task_curves.csv',
            'convergence_by_trial.csv','normalization_scales.csv','final_scores.csv']},
        script_sha256=sha(Path(__file__)))
    metadata['output_sha256']={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.png','.pdf','.svg','.csv','.npz']}
    (OUT/'audit.json').write_text(json.dumps(metadata,indent=2))
    table='\n'.join(f'| {r["label"]} | {r["mean_score_at100"]:.4f} |' for r in final)
    (OUT/'README.md').write_text(f'''# ML convergence for the selected main methods

Generated {metadata['generated_at']}. Uses the audited result snapshot from {audit['generated_at']}.

![ML convergence](ml_convergence_main_methods_y05.png)

Nine methods are shown: ckpt32 LLM + RGPE, RGPE, LOLBO, TPE, BORA, ToSFiT, FSBO, BOLT and SemanticOPT. The ckpt32 curve is specifically `ckpt32_rgpe`, not the previous checkpoint or retry5 variant. FSBO is the standalone **FSBO minmax** method relabeled as requested; the original FSBO curve is omitted. The requested “osfit” is interpreted as ToSFiT.

All nine curves use the same 132 tasks (90 classification, 42 regression), seed 1, and 100 recorded attempts per task. The y-axis is **0.5–1.0**; higher is better. Values below 0.5 are simply outside the displayed range, not changed in the data. An 80-attempt view and classification/regression panels are included.

| Method | Mean normalized best score at attempt 100 |
| --- | ---: |
{table}

Normalization is kept fixed to the audited 15-method comparison: for each task, pool finite measured performance, remove the worst floor(20%) only when choosing normalization bounds, and clip normalized incumbents to [0,1]. Classification performance is balanced accuracy; regression performance is negative MSE. Selecting nine displayed methods does **not** change these scales. Every task is equally weighted; failed or timed-out attempts consume the budget and retain the incumbent. This normalized ML score differs from the native TaskSet score in the separate TaskSet plot.

The build independently reproduced all 132 normalization bounds, all {norm.size:,} selected per-task normalized values and {checked:,} previous aggregate values (all tasks, classification, regression). Attempts are contiguous, trajectories are complete and monotone, and no missing value is padded. Source hashes and method status counts are in `audit.json`.

ToSFiT is the recorded mixed-schedule campaign: {audit['tosfit_recipe']}. Historical ckpt32 training-lineage and differing timeout policies remain limitations of the source comparison. These are descriptive single-seed results, not a newly controlled rerun.

PNG, PDF and SVG versions are provided. `convergence.csv`, `final_scores.csv`, `per_task_curves.csv`, `per_task_curves.npz` and `normalization_scales.csv` retain the plotted data. No running experiment or result ledger was changed.

Reproduce: `/root/data/cys/baseline/envs/bl_taskset_lolbo/bin/python {Path(__file__).resolve()}`.
''')
    print(json.dumps(dict(output=str(OUT),methods=LABELS,ylim=[.5,1],final_scores=final,validation=metadata['validation']),indent=2))
if __name__=='__main__':main()
