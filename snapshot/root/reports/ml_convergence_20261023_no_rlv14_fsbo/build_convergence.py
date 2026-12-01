"""Compare recorded ML attempts, preserving incomplete OptFormer coverage."""

import csv
import importlib.util
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/ml_convergence_20261013_bora/all_completed_methods')
spec = importlib.util.spec_from_file_location('bora_plot', PRIOR.parent/'build_convergence.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
base, archive = b.base, b.archive
reference = b.old.previous.completed.previous.reference
BASE = Path('/root/data/cys/baseline/campaigns')
CAMPAIGNS = {'tosfit': BASE/'ml_tosfit_132_20261014_long',
             'optformer': BASE/'ml_optformer_132_20261007'}
EXCLUDED = 'rl_v14_fsbo_bolt_warm'
PARTIAL = 'cls/dionis/random_forest'
base.LABELS.update(tosfit='ToSFiT (ML; mixed schedule)', optformer='OptFormer (ML)')
base.COLORS.update(tosfit='#AA8200', optformer='#38A184')
csv.field_size_limit(2**30)


def load_new(method, keys, manifest_hash):
    root = CAMPAIGNS[method]
    protocol = archive.load_json(root/'protocol.json')
    assert protocol['seed'] == 1 and protocol['methods'] == [method]
    assert base.file_digest(root/'tasks_132.json') == protocol['manifest_sha256'] == manifest_hash
    tasks = archive.load_json(root/'tasks_132.json')
    assert sorted('/'.join(t[k] for k in ('task_type','dataset','algorithm')) for t in tasks) == keys
    perf, statuses, sources = {}, {}, []
    counts = Counter()
    for key in keys:
        progress = archive.load_json(root/'sessions'/method/key/'progress.json')
        expected = 88 if method == 'optformer' and key == PARTIAL else 100
        assert progress['attempts'] == expected, (method, key, progress)
        if expected == 100:
            assert progress['budget_exhausted'] and not progress['pending']
        path = Path(progress['trajectory'])
        assert path.is_relative_to(root/'outputs'/method)
        with archive.open_text(path, newline='') as stream:
            text = stream.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        assert [int(r['iter_idx']) for r in rows] == list(range(expected))
        values = np.array([float(r['perf']) for r in rows])
        states = [r['evaluation_status'] for r in rows]
        successful = np.array([s == 'SUCCESS' for s in states])
        assert set(states) <= {'SUCCESS','FAILED','ERROR','TIMEOUT'}
        assert np.isfinite(values[successful]).all() and np.isneginf(values[~successful]).all()
        assert int(successful.sum()) == progress['successful']
        assert int((~successful).sum()) == progress['failed']
        assert np.allclose(np.maximum.accumulate(values), [float(r['best_so_far']) for r in rows],
                           atol=1e-12, rtol=1e-12)
        assert ((values[successful] >= 0) & (values[successful] <= 1)).all() if key.startswith('cls/') else (values[successful] <= 0).all()
        config = archive.load_json(path.parent/'config.json')
        algorithm = key.rsplit('/',1)[1]
        assert config['seed'] == 1 and config['optimizer'] == method
        assert config['include_algorithms'] == [algorithm]
        assert config['metric'] == ('bal_acc' if key.startswith('cls/') else 'mse')
        for row in rows:
            assert row['oracle_called'] == 'True'
            assert float(row['evaluation_limit_seconds']) == 2400
            assert json.loads(row['config_json'])['algorithm'] == algorithm
        perf[key], statuses[key] = values.tolist(), states
        counts.update(states)
        sources.append(dict(task_id=key, trajectory=str(path),
            sha256=b.analysis.digest(text.encode()), attempts=expected, pending=progress['pending']))
    print(method, dict(counts), flush=True)
    return perf, statuses, sources, dict(counts)


def score(perf, methods, keys):
    measured = np.full((len(methods),len(keys),100), np.nan)
    for i,m in enumerate(methods):
        for k,key in enumerate(keys):
            values = perf[m][key]
            measured[i,k,:len(values)] = values
    best = np.maximum.accumulate(np.where(np.isnan(measured), -np.inf, measured), axis=2)
    best[np.isnan(measured)] = np.nan
    norm, ranks = np.full_like(best,np.nan), np.full_like(best,np.nan)
    scales = []
    for k,key in enumerate(keys):
        pool = sorted(measured[:,k][np.isfinite(measured[:,k])].tolist())
        dropped = math.floor(.2*len(pool))
        lo,hi = pool[dropped],pool[-1]
        assert hi > lo, ('Degenerate normalization pool',key)
        norm[:,k] = np.clip((best[:,k]-lo)/(hi-lo),0,1)
        scales.append(dict(task_id=key,pool_size=len(pool),n_dropped_for_scale=dropped,
                           scale_min=lo,scale_max=hi))
        for t in range(100):
            scores = {m:best[i,k,t] for i,m in enumerate(methods) if not np.isnan(best[i,k,t])}
            direct = reference.normalize_from_pooled_drop_worst(scores,pool,drop_worst_frac=.2)
            assert all(math.isclose(norm[methods.index(m),k,t],v,abs_tol=1e-12) for m,v in direct.items())
            if len(scores) < len(methods):
                continue
            r = reference.task_ranks(scores)
            failures = [m for m,v in scores.items() if np.isneginf(v)]
            if failures:
                average = (len(methods)-len(failures)+1+len(methods))/2
                r.update({m:average for m in failures})
            ranks[:,k,t] = [r[m] for m in methods]
            assert math.isclose(sum(r.values()),len(methods)*(len(methods)+1)/2)
    assert np.nanmin(np.diff(norm,axis=2)) >= -1e-12
    return measured,best,norm,ranks,scales


def aggregate(norm,ranks,methods,keys):
    cls = np.array([k.startswith('cls/') for k in keys])
    return {m:dict(mean_norm=norm[i].mean(axis=0),mean_cls_norm=norm[i,cls].mean(axis=0),
                   mean_rgs_norm=norm[i,~cls].mean(axis=0),avg_rank=ranks[i].mean(axis=0),
                   avg_rank_cls=ranks[i,cls].mean(axis=0),avg_rank_rgs=ranks[i,~cls].mean(axis=0))
            for i,m in enumerate(methods)}


def draw(curves,keys,destination,rounds=100,rank=False,full=False):
    plt=base.plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    main='avg_rank' if rank else 'mean_norm'
    last=lambda m: np.flatnonzero(np.isfinite(curves[m][main][:rounds]))[-1]
    methods=sorted(curves,key=lambda m:curves[m][main][last(m)],reverse=not rank)
    cls=sum(k.startswith('cls/') for k in keys)
    fig=plt.figure(figsize=(14.2,10.8))
    grid=fig.add_gridspec(2,2,height_ratios=[1.45,1],hspace=.43,wspace=.21)
    panels=[(fig.add_subplot(grid[0,:]),main,f'All {len(keys)} tasks: equal weight per task'),
            (fig.add_subplot(grid[1,0]),'avg_rank_cls' if rank else 'mean_cls_norm',f'Classification: {cls} tasks'),
            (fig.add_subplot(grid[1,1]),'avg_rank_rgs' if rank else 'mean_rgs_norm',f'Regression: {len(keys)-cls} tasks')]
    for axis,field,title in panels:
        for m in methods:
            end=last(m)+1
            label=f'{base.LABELS[m]}: {curves[m][main][end-1]:.4f}'
            if end != rounds:
                label += f' (r{end})'
            # Use the same task coverage on all three panels.
            style='--' if m in ('rl_v14','bora','optformer') else '-.' if m in ('tosfit','fsbo_minmax') else '-'
            axis.step(range(1,end+1),curves[m][field][:end],where='post',color=base.COLORS[m],
                      linewidth=2.7 if m in ('tosfit','optformer','rl_v14') else 1.7,
                      linestyle=style,label=label)
        axis.set(xlim=(1,rounds),ylim=(len(methods)+.1,.9) if rank else (0 if full else .5,1.01),
                 xlabel='Actual evaluation attempts',title=title,
                 ylabel='Average rank (lower is better)' if rank else 'Normalized best-so-far score')
        axis.set_xticks([x for x in (1,10,20,40,60,80,88,100) if x<=rounds and (x!=88 or rank)])
        axis.grid(axis='y',alpha=.22)
    fig.legend(*panels[0][0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.054),
               ncol=3,frameon=False,fontsize=9,title=f'Values at round {rounds}, except where marked',title_fontsize=10)
    fig.suptitle('ML Test '+('Average Rank' if rank else 'Convergence')+': Latest Available Results',fontsize=17,y=.975)
    description='Raw incumbents; ties share ranks' if rank else 'Pooled min-max, worst 20% dropped'
    fig.text(.5,.938,f'Seed 1 | {len(methods)} methods | {description} | RL-v14 + FSBO excluded',ha='center',fontsize=10)
    note='OptFormer stops at round 88: one task is incomplete.' if len(keys)==132 else 'Matched complete cohort: dionis / Random Forest excluded for every method.'
    fig.text(.5,.029,note+' ToSFiT retains its recorded schedule changes.',ha='center',fontsize=9,color='#555555')
    fig.text(.5,.011,'Failures consume attempts and preserve the incumbent. Original and standalone minmax FSBO are included.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(top=.875,bottom=.265,left=.075,right=.975)
    destination.mkdir(parents=True,exist_ok=True)
    name='average_rank_convergence_seed1' if rank else 'convergence_pooled_drop20pct_seed1'
    for ext in ('png','pdf'):
        fig.savefig(destination/f'{name}.{ext}',dpi=180)
    plt.close(fig)


def build(perf,statuses,methods,keys,destination):
    measured,best,norm,ranks,scales=score(perf,methods,keys)
    curves=aggregate(norm,ranks,methods,keys)
    common=min(len(perf[m][k]) for m in methods for k in keys)
    final,rows,tasks,algorithms=[],[],[],[]
    number=lambda value: float(value) if np.isfinite(value) else None
    for i,m in enumerate(methods):
        states=Counter(s for key in keys for s in statuses[m][key])
        final.append(dict(method=m,tasks=len(keys),completed_tasks=sum(len(perf[m][k])==100 for k in keys),
            attempts=sum(states.values()),mean_norm_at_100=number(curves[m]['mean_norm'][-1]),
            mean_norm_at_common_round=float(curves[m]['mean_norm'][common-1]),common_round=common,
            avg_rank_at_common_round=float(curves[m]['avg_rank'][common-1]),
            successful=states['SUCCESS'],timeouts=states['TIMEOUT'],failed=states['FAILED']+states['ERROR']))
        for t in range(100):
            rows.append(dict(method=m,trial=t+1,tasks=len(keys),
                             **{f:number(v[t]) for f,v in curves[m].items()}))
        for k,key in enumerate(keys):
            for t,state in enumerate(statuses[m][key]):
                tasks.append(dict(method=m,task_id=key,trial=t+1,evaluation_status=state,
                    measured_perf=measured[i,k,t],best_so_far=best[i,k,t],normalized_best_so_far=norm[i,k,t],
                    task_rank=number(ranks[i,k,t])))
        for algorithm in sorted({key.rsplit('/',1)[1] for key in keys}):
            mask=np.array([key.endswith('/'+algorithm) for key in keys])
            algorithms.append(dict(method=m,algorithm=algorithm,tasks=int(mask.sum()),
                mean_norm_at_100=number(norm[i,mask,-1].mean()),
                mean_norm_at_common_round=float(norm[i,mask,common-1].mean()),
                avg_rank_at_common_round=float(ranks[i,mask,common-1].mean()),common_round=common))
    final.sort(key=lambda r:-(r['mean_norm_at_100'] if r['mean_norm_at_100'] is not None else -1))
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in [('final_scores.csv',final),('convergence_by_trial.csv',rows),
                      ('normalized_task_curves.csv',tasks),('normalization_scales.csv',scales),
                      ('by_algorithm.csv',algorithms)]:
        base.write_csv(destination/name,data)
    draw(curves,keys,destination)
    draw(curves,keys,destination/'full_range',full=True)
    draw(curves,keys,destination/'round80',rounds=80)
    draw(curves,keys,destination,rounds=common,rank=True)
    return final


def main():
    prior=archive.load_json(PRIOR/'audit.json')
    perf,statuses=b.old.read_curves(PRIOR/'normalized_task_curves.csv')
    keys=sorted(perf[prior['methods'][0]])
    b.reproduce(perf,prior['methods'],keys,PRIOR)
    print('Reproduced all previous score and rank curves.',flush=True)
    methods=[m for m in prior['methods'] if m!=EXCLUDED]+list(CAMPAIGNS)
    provenance={}
    for method in CAMPAIGNS:
        perf[method],statuses[method],sources,counts=load_new(method,keys,prior['manifest_sha256'])
        provenance[method]=dict(sources=sources,status_counts=counts,
            protocol_sha256=base.file_digest(CAMPAIGNS[method]/'protocol.json'))
    assert len(methods)==15 and len(keys)==132 and EXCLUDED not in methods
    final=build(perf,statuses,methods,keys,OUT)
    matched=[k for k in keys if all(len(perf[m][k])==100 for m in methods)]
    assert len(matched)==131 and set(keys)-set(matched)=={PARTIAL}
    comparison=build(perf,statuses,methods,matched,OUT/'matched131')
    # Reuse the established full-coverage scorer as an independent numerical check.
    _,_,norm,ranks,_=b.old.previous.completed.score(perf,methods,matched)
    for row in comparison:
        i=methods.index(row['method'])
        assert math.isclose(row['mean_norm_at_100'],norm[i,:,-1].mean(),abs_tol=1e-12)
        assert math.isclose(row['avg_rank_at_common_round'],ranks[i,:,-1].mean(),abs_tol=1e-12)
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    audit=dict(generated_at=now,methods=methods,excluded_method=EXCLUDED,tasks=keys,
        source_provenance=provenance,prior_data_sha256=base.file_digest(PRIOR/'normalized_task_curves.csv'),
        prior_audit_sha256=base.file_digest(PRIOR/'audit.json'),script_sha256=base.file_digest(Path(__file__)),
        reference_sha256=base.file_digest(base.REFERENCE),manifest_sha256=prior['manifest_sha256'],
        seed=1,drop_worst_fraction=.2,weighting='Equal per task: 90/132 classification, 42/132 regression',
        normalization_pool='All finite recorded attempts up to 100 from the 15 included methods',
        optformer_missing=dict(task=PARTIAL,completed_attempts=88,unrecorded_attempts=12),
        matched131_excluded=[PARTIAL],previous_curves_reproduced=True,independent_score_check=True,
        tosfit_recipe='Mixed recorded schedule: 16 samples/every round, then 8/every 4, then 8/every 8')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    table='\n'.join(f"| {base.LABELS[r['method']]} | {r['mean_norm_at_100']:.6f} | {r['avg_rank_at_common_round']:.3f} |" for r in comparison)
    (OUT/'README.md').write_text(f'''# Updated ML Convergence

Generated {now}. Included 15 methods; excluded only RL-v14 + FSBO minmax +
BOLT warm starts. Original FSBO and standalone FSBO minmax remain included.

The main figure uses all 132 tasks (90 classification, 42 regression), seed 1.
OptFormer is recorded through round 88 on dionis/random_forest; its line stops
at 88 on all panels. No missing evaluation is imputed. Full-cohort ranks also
stop at 88. final_scores.csv explicitly distinguishes round-100 scores from
common-round scores/ranks; OptFormer's 132-task round-100 score is blank.

matched131 removes that same task from every method, giving a full 100-round
comparison (89 classification, 42 regression). This is a different cohort.

| Method | Mean normalized score, matched 131 | Average rank, matched 131 |
| --- | ---: | ---: |
{table}

Per task, pool all finite measured scores from the included methods and up to
100 committed attempts, drop floor(20% of the pool) lowest scores for the
normalization bounds, then clip normalized incumbents to [0,1]. Each task has
equal weight. Classification uses balanced accuracy; regression uses negative
MSE. Failed/timed-out calls count as attempts and retain the incumbent. Ranks
use raw incumbents and averaged ties (absolute tolerance 1e-12). Including new
methods changes the scales and ranks; compare values within this report.

ToSFiT retained completed work when its recipe changed: 16 responses and an
update every round, then eight responses and updates every four rounds, then
every eight rounds. It is a mixed-schedule campaign. OptFormer is intentionally
incomplete on one task. Historical ckpt32 training-lineage and differing timeout
policies remain limitations. These are descriptive, single-seed results.

The loader checked manifests, seeds, metrics, contiguous attempts, real oracle
calls, ConfigSpace algorithm IDs, 2400-second policy, statuses and incumbents
for new trajectories. Prior curves/ranks were reproduced; new normalization
and matched-cohort ranks were independently checked against the reference.
CSV files, input hashes, and per-task source hashes are provided alongside PNG/PDF.
''')
    print(json.dumps(dict(main132=final,matched131=comparison)),flush=True)


if __name__=='__main__':
    main()
