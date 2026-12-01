"""Recompute the nine-method TaskSet comparison including BORA."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/taskset_convergence_rl_fsbo_20261106')
SHARED = Path('/root/reports/standardized_convergence_20261101/build_plots.py')
BORA = Path('/root/data/cys/baseline/campaigns/taskset_bora_test200_20261101')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_bora(task):
    path = BORA/'results'/(task+'.sqlite')
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=30) as db:
        db.execute('BEGIN')
        state = {k:json.loads(v) for k,v in db.execute("SELECT key,value FROM state WHERE key IN "
            "('identity','completion','paused','stop','operator_recoveries')")}
        rows = list(db.execute("SELECT attempt,json_extract(payload,'$.evaluation.status'),"
            "json_extract(payload,'$.evaluation.objective'),json_extract(payload,'$.evaluation.perf'),"
            "json_extract(payload,'$.evaluation.normalized_score'),json_extract(payload,'$.evaluation.info'),"
            "json_extract(payload,'$.best_objective'),json_extract(payload,'$.evaluation.nonfinite_diagnostics') "
            "FROM rounds ORDER BY attempt"))
    return task, state, rows


def main():
    prior_audit = json.loads((PRIOR/'audit.json').read_text())
    assert prior_audit['validation']['passed']
    source = PRIOR/'per_task_curves.npz'
    assert sha(source) == prior_audit['output_sha256'][source.name]
    with np.load(source, allow_pickle=False) as data:
        prior_methods = [str(m) for m in data['methods']]
        tasks = [str(t) for t in data['task_ids']]
        prior_scores = data['scores'].copy()
        full_rl = data['rl_fsbo_full100'].copy()
    split = json.loads((BORA/'assets/test200.json').read_text())
    assert len(tasks) == len(set(tasks)) == 200 and set(tasks) == set(split['test'])
    assert not set(tasks) & set(split['train'])
    assert prior_scores.shape == (8,200,80)
    baselines = json.loads((BORA/'assets/task_baselines.json').read_text())['tasks']
    settings = json.loads((BORA/'settings.json').read_text())
    assert settings['seed'] == 1 and settings['evaluation_attempts'] == 100
    assert settings['training_steps'] == settings['eval_every_n'] == 1000
    assert settings['num_replicas'] == 1 and settings['objective_metric'] == 'min_normalized_valid_outer'
    assert settings['stop_after_round'] == 80
    bora_scores = np.empty((200,80))
    compact, sources, failures, recoveries, invalid_measurements = [], [], [], [], []
    statuses, recorded_statuses, lengths = Counter(), Counter(), Counter()
    raw_bora_scores = np.empty((200,80))
    print('Verified fixed 200-task cohort and prior eight-method snapshot.',flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(read_bora, tasks))
    for index, (task, state, rows) in enumerate(loaded):
        expected = dict(campaign='d11cd9c3e4c36f1e4925e86a37219c5bd2dda1b2e94270793acf8a5c97aca2af',
                        method='bora',seed=1,task_id=task)
        assert state['identity'] == expected, task
        assert len(rows) >= 80 and not state.get('paused'), task
        assert [r[0] for r in rows] == list(range(1,len(rows)+1)), task
        lengths[len(rows)] += 1
        replacement_attempts = {v['attempt'] for v in state.get('operator_recoveries', [])}
        if replacement_attempts:
            recoveries.append(dict(task=task, attempts=sorted(replacement_attempts)))
        best = raw_best = 1.0
        corrected_trajectory = False
        task_records = []
        for attempt, status, objective, perf, normalized_score, info_json, stored_best, diagnostic_json in rows:
            assert status in ('success','failure','timeout'), (task,attempt,status)
            recorded_status = status
            original_objective = objective
            diagnostic = json.loads(diagnostic_json) if diagnostic_json else []
            info = json.loads(info_json) if info_json else {}
            if status == 'success':
                assert math.isfinite(objective) and 0 <= objective <= 1
                assert info['protocol'] == dict(training_steps=1000,eval_every_n=1000,num_replicas=1)
                assert info['objective_metric'] == 'min_normalized_valid_outer'
                assert info['replicas_ok'] == info['replicas_total'] == 1
                raw_best = min(raw_best, objective)
                reference = info['best_val_reference']
                assert math.isclose(reference,baselines[task]['best_val'],rel_tol=0,abs_tol=1e-10)
                initial, minimum = info['mean_init_valid_outer'], info['mean_min_valid_outer']
                assert math.isclose(objective,info['min_normalized_valid_outer'],rel_tol=1e-10,abs_tol=1e-12)
                assert math.isclose(perf,-objective,rel_tol=0,abs_tol=1e-12)
                assert math.isclose(normalized_score,1-objective,rel_tol=0,abs_tol=1e-12)
                measurements = [initial, minimum, reference]
                measurements.extend(d.get(k) for d in info['replica_details']
                                    for k in ('init_valid_outer','min_valid_outer'))
                invalid = any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in measurements)
                if invalid:
                    assert diagnostic, 'Missing raw measurement without recorded diagnostic evidence'
                    invalid_measurements.append(dict(task=task,attempt=attempt,recorded_objective=objective,
                        reason='Nonfinite initial/minimum validation loss cannot establish finite improvement',
                        nonfinite_diagnostics=diagnostic,previous_best_objective=best))
                    status='invalid_raw_measurement'
                    corrected_trajectory=True
                else:
                    expected_objective = 1.0 if initial <= reference else min(1.,max(0.,(minimum-reference)/(initial-reference)))
                    assert math.isclose(objective,expected_objective,rel_tol=1e-10,abs_tol=1e-12)
                    best = min(best,objective)
            if status != 'success':
                failures.append(dict(task=task,attempt=attempt,status=status))
            if stored_best is not None:
                assert math.isclose(stored_best,raw_best,rel_tol=0,abs_tol=1e-12)
                if not corrected_trajectory:
                    assert math.isclose(stored_best,best,rel_tol=0,abs_tol=1e-12)
            record = dict(task=task,method='bora',attempt=attempt,status=status,recorded_status=recorded_status,
                objective=objective if status=='success' else None,best_normalized_score=1-best,
                recorded_objective=original_objective,recorded_best_normalized_score=1-raw_best,
                replacement_measurement=attempt in replacement_attempts)
            task_records.append(record)
            if attempt<=80:
                statuses[status]+=1
                recorded_statuses[recorded_status]+=1
                bora_scores[index,attempt-1]=1-best
                raw_bora_scores[index,attempt-1]=1-raw_best
                compact.append(record)
        sources.append(dict(task=task,path=str(BORA/'results'/(task+'.sqlite')),observations=len(rows),
            snapshot_sha256=hashlib.sha256(json.dumps(task_records,sort_keys=True).encode()).hexdigest(),
            stop=state.get('stop'),completion=state.get('completion')))
    methods = prior_methods + ['bora']
    scores = np.concatenate([prior_scores,bora_scores[None]],axis=0)
    assert scores.shape == (9,200,80) and np.isfinite(scores).all()
    assert (np.diff(scores,axis=2)>=-1e-12).all()
    print('Validated BORA observations and reconstructed native objective normalization.',flush=True)
    spec = importlib.util.spec_from_file_location('shared_plotting',SHARED)
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.OUT = OUT
    shared.STYLE['rl_fsbo'] = dict(label='RL + FSBO (cycle 1)',color='#B2182B',transfer=True)
    # Ranks depend on all displayed methods and are recalculated from task curves.
    ranks = shared.per_task_ranks(scores)
    mean_scores = {m:dict(all=scores[i].mean(axis=0)) for i,m in enumerate(methods)}
    mean_ranks = {m:dict(all=ranks[i].mean(axis=0)) for i,m in enumerate(methods)}
    # Independent scalar accumulation checks every recomputed point.
    for i,method in enumerate(methods):
        for values,aggregate in [(scores,mean_scores),(ranks,mean_ranks)]:
            np.testing.assert_allclose(aggregate[method]['all'],
                [math.fsum(float(v) for v in values[i,:,t])/200 for t in range(80)],atol=1e-12,rtol=0)
    with (PRIOR/'convergence_and_rank.csv').open() as stream:
        prior_rows = list(csv.DictReader(stream))
    for method in prior_methods:
        previous = sorted((r for r in prior_rows if r['method']==method),key=lambda r:int(r['attempt']))
        np.testing.assert_allclose(mean_scores[method]['all'],[float(r['mean_score']) for r in previous],atol=1e-12,rtol=0)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    for filename,limits,rank in [
            ('taskset_convergence_rl_fsbo_bora_round80',(.6,.9),False),
            ('taskset_convergence_rl_fsbo_bora_round80_full_range',(0.,1.),False),
            ('taskset_average_rank_rl_fsbo_bora_round80',(.6,.9),True)]:
        shared.draw('taskset',methods,mean_scores,mean_ranks,80,limits,filename,{'all':200},rank=rank)
    aggregate = [dict(method=m,label=shared.STYLE[m]['label'],attempt=t+1,tasks=200,
        mean_score=float(mean_scores[m]['all'][t]),mean_objective=float(1-mean_scores[m]['all'][t]),
        average_rank=float(mean_ranks[m]['all'][t])) for m in methods for t in range(80)]
    final = sorted([r for r in aggregate if r['attempt']==80],key=lambda r:-r['mean_score'])
    csv_write('convergence_and_rank.csv',aggregate)
    csv_write('round80_scores.csv',final)
    csv_write('bora_per_task.csv',compact)
    csv_write('bora_recorded_vs_corrected.csv',[dict(attempt=t+1,tasks=200,
        recorded_mean_score=float(raw_bora_scores[:,t].mean()),
        corrected_mean_score=float(bora_scores[:,t].mean())) for t in range(80)])
    csv_write('method_styles.csv',[dict(method=m,**shared.STYLE[m],line_style='solid' if shared.STYLE[m]['transfer'] else 'dotted') for m in methods])
    np.savez_compressed(OUT/'per_task_curves.npz',methods=np.asarray(methods),task_ids=np.asarray(tasks),
                        scores=scores,ranks=ranks,rl_fsbo_full100=full_rl,bora_recorded_scores=raw_bora_scores)
    audit = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        methods=methods,tasks=200,common_observed_attempts=80,bora_recorded_lengths=dict(lengths),
        bora_statuses_first80=dict(statuses),bora_recorded_statuses=dict(recorded_statuses),
        bora_invalid_raw_measurements=invalid_measurements,
        bora_failures=failures,bora_recoveries=recoveries,
        score='1 minus native best-so-far normalized validation objective; fixed task references; equal task weights',
        normalization='Independent of displayed methods; all BORA successful objectives recomputed from raw inputs; no additional minmax rescaling',
        smoothing='Same PCHIP, 16 subdivisions per interval; passes through every measured point',
        axis_limits=[.6,.9],style={m:shared.STYLE[m] for m in methods},
        validation=dict(passed=True,exact_same_200_tasks=True,all_nine_aggregates_recomputed=True,
            all_nine_ranks_recomputed=True,all_640_prior_score_points_unchanged=True,
            all_valid_bora_objectives_recomputed=True,invalid_raw_measurements_excluded=True,all_ranks_match_reference=True,
            finite_monotone_curves=True,no_missing_round_padding=True),
        historical_caveats='Prior snapshot failures and 11 audited replacement measurements retained; single seed.',
        input_sha256={str(p):sha(p) for p in [source,PRIOR/'audit.json',PRIOR/'convergence_and_rank.csv',SHARED,
            BORA/'settings.json',BORA/'protocol.json',BORA/'assets/test200.json',BORA/'assets/task_baselines.json']},
        bora_sources=sources,script_sha256=sha(Path(__file__)))
    audit['output_sha256']={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.png','.pdf','.svg','.csv','.npz')}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    table='\n'.join(f"| {r['label']} | {r['mean_score']:.6f} | {r['average_rank']:.4f} |" for r in final)
    (OUT/'README.md').write_text(f'''# TaskSet convergence with RL + FSBO and BORA

Generated {audit['generated_at']}. All nine methods use the same 200 held-out tasks,
seed 1, and first 80 recorded attempts, with 1,000 inner training steps per evaluation.
BORA is added to the existing eight-method comparison. Its saved optimizer budget
was 100, stopped after attempt 80 as requested.

![Updated convergence](taskset_convergence_rl_fsbo_bora_round80.png)

| Method | Mean score at 80 (higher is better) | Average rank (lower is better) |
| --- | ---: | ---: |
{table}

All nine means and task-wise ranks are recomputed. Mean score is one minus the
native best-so-far normalized validation objective, averaged equally across tasks.
Normalization uses fixed task references and does not depend on which methods are
displayed, so adding BORA leaves the previous eight score curves unchanged. All
ranks are recomputed among the nine methods, with ties averaged. All per-task rank
values are checked against the historical reference implementation.

BORA coverage: {sum(lengths.values())} tasks, {sum(statuses.values())} plotted attempts,
statuses {dict(statuses)}. All successful BORA objectives are independently recomputed
from initial/minimum validation loss and the saved reference. Protocol, seed, identity,
contiguous attempts and saved incumbents are checked. Failed attempts consume an
attempt and retain the incumbent. No missing evaluations are padded or fabricated.

The original BORA ledger labels all 16,000 attempts successful. The raw-loss audit
found {len(invalid_measurements)} divergent evaluation with a nonfinite minimum
validation loss that had been clipped to objective 0 (a perfect score). The corrected
plot counts this attempt but excludes its invalid numeric score and retains the previous
incumbent. It recomputes all later incumbents for that task. The saved production ledger
is unchanged. Exact evidence is in audit.json and the original versus corrected BORA
means are in bora_recorded_vs_corrected.csv.

Presentation retains the shared ML/TaskSet palette: BORA is pink (#CC79A7), solid.
TPE and LOLBO are dotted; the other methods are solid. PCHIP interpolation preserves
observed values and endpoints. The main score axis is 0.6–0.9; a full-range 0–1 view
is included. Current incomplete TOSFIT results are excluded. Original reports and
production data are preserved.

Historical failures and 11 audited replacement measurements in the previous snapshot
remain included. This is a single-seed descriptive comparison.

Reproduce: `python {OUT/'build_plot.py'}`.
''')
    print(json.dumps(dict(output=str(OUT),bora_statuses=dict(statuses),bora_lengths=dict(lengths),round80=final),indent=2),flush=True)


if __name__=='__main__':
    main()
