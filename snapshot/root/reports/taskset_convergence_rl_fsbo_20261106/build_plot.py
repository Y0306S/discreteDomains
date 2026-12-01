"""Add the completed cycle-one RL hybrid to the fixed TaskSet comparison."""
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = Path('/root/reports/standardized_convergence_20261101')
SNAPSHOT = Path('/root/reports/taskset_convergence_20261101')
CAMPAIGN = Path('/root/data/cys/baseline/artifacts/taskset_rl_round1_fsbo_test200_20261105')
BASELINES = Path('/root/data/cys/baseline/campaigns/taskset_bora_test200_20261101/assets/task_baselines.json')
ADAPTER = Path('/root/data/cys/baseline/artifacts/taskset_orpo_grpo_hard24_cycles2_20261102_r1/cycles/round1/adapter_model.safetensors')
SPLIT = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/taskset_s1b_s2g_train838_20261029_v2/test200.json')
PROTOCOL = dict(training_steps=1000, eval_every_n=1000, num_replicas=1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    spec = importlib.util.spec_from_file_location('shared_plotting', SOURCE/'build_plots.py')
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.OUT = OUT
    shared.STYLE['rl_fsbo'] = dict(label='RL + FSBO (cycle 1)', color='#B2182B', transfer=True)
    methods = shared.DL_METHODS + ['rl_fsbo']
    manifest = json.loads((SNAPSHOT/'manifest.json').read_text())
    source_file = SNAPSHOT/'common80_per_task.npz'
    assert sha(source_file) == manifest['output_sha256'][source_file.name]
    with np.load(source_file, allow_pickle=False) as data:
        tasks = data['task_ids'].copy()
        prior = np.asarray([data[m] for m in shared.DL_METHODS])
    split = json.loads(SPLIT.read_text())
    assert len(tasks) == len(set(tasks)) == 200 and set(tasks) == set(split['test'])
    assert not set(tasks) & set(split['train'])
    assert prior.shape == (7, 200, 80)
    baselines = json.loads(BASELINES.read_text())['tasks']
    split_sha, adapter_sha = sha(SPLIT), sha(ADAPTER)
    full = np.empty((200, 100))
    observations, sources = [], []
    for index, task in enumerate(tasks):
        path = CAMPAIGN/'test'/str(task)/'llm_fsbo/seed1/history.json'
        content = path.read_bytes()
        history = json.loads(content)
        meta = history['meta_info']
        assert history['task_id'] == task and meta['task_id'] == task
        assert meta['domain'] == 'taskset' and meta['seed'] == 1
        assert meta['budget'] == 100 and not meta['dummy']
        assert meta['protocol'] == PROTOCOL and meta['objective_metric'] == 'min_normalized_valid_outer'
        assert meta['adapter_sha256'] == adapter_sha and meta['split_sha256'] == split_sha
        assert meta['fsbo_scaling'] == 'minmax'
        rows = history['observations']
        assert len(rows) == 100
        done = json.loads((CAMPAIGN/'dispatch'/(str(task)+'.done.json')).read_text())
        assert done['evaluated'] == 100 and done['returncode'] == 0
        best = 1.0
        for attempt, row in enumerate(rows, 1):
            objective = float(row['objectives'][0])
            assert row['trial_state'] == 0 and math.isfinite(objective) and 0 <= objective <= 1
            info = row['extra_info']['info']
            assert info['protocol'] == PROTOCOL and info['objective_metric'] == 'min_normalized_valid_outer'
            assert info['replicas_ok'] == info['replicas_total'] == 1
            reference = info['best_val_reference']
            assert math.isclose(reference, baselines[str(task)]['best_val'], abs_tol=1e-10)
            initial, minimum = info['mean_init_valid_outer'], info['mean_min_valid_outer']
            expected = 1.0 if initial <= reference else min(1., max(0., (minimum-reference)/(initial-reference)))
            assert math.isclose(objective, expected, rel_tol=1e-10, abs_tol=1e-12)
            assert math.isclose(objective, info['min_normalized_valid_outer'], rel_tol=1e-10, abs_tol=1e-12)
            best = min(best, objective)
            full[index, attempt-1] = 1-best
            observations.append(dict(task=task, method='rl_fsbo', attempt=attempt, objective=objective,
                                     best_normalized_score=1-best, trial_state=0))
        sources.append(dict(task=task, path=str(path), sha256=hashlib.sha256(content).hexdigest(), observations=100))
    values = np.concatenate([prior, full[None, :, :80]], axis=0)
    assert values.shape == (8, 200, 80) and np.isfinite(values).all()
    assert np.all(np.diff(values, axis=2) >= -1e-12)
    # Reproduce all seven existing mean curves before adding the new method.
    with (SOURCE/'taskset_convergence_and_rank.csv').open() as stream:
        old_rows = list(csv.DictReader(stream))
    for i, method in enumerate(shared.DL_METHODS):
        old = sorted((r for r in old_rows if r['method'] == method), key=lambda r:int(r['attempt']))
        np.testing.assert_allclose(values[i].mean(axis=0), [float(r['mean_score_all']) for r in old], atol=1e-12, rtol=0)
    ranks = shared.per_task_ranks(values)
    scores = {m:dict(all=values[i].mean(axis=0)) for i,m in enumerate(methods)}
    mean_ranks = {m:dict(all=ranks[i].mean(axis=0)) for i,m in enumerate(methods)}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    shared.draw('taskset', methods, scores, mean_ranks, 80, (.6,.9),
                'taskset_convergence_rl_fsbo_round80', {'all':200})
    shared.draw('taskset', methods, scores, mean_ranks, 80, (0.,1.),
                'taskset_convergence_rl_fsbo_round80_full_range', {'all':200})
    shared.draw('taskset', methods, scores, mean_ranks, 80, (.6,.9),
                'taskset_average_rank_rl_fsbo_round80', {'all':200}, rank=True)
    aggregates = [dict(method=m, label=shared.STYLE[m]['label'], attempt=t+1, tasks=200,
        mean_score=float(scores[m]['all'][t]), mean_objective=float(1-scores[m]['all'][t]),
        average_rank=float(mean_ranks[m]['all'][t])) for m in methods for t in range(80)]
    csv_write('convergence_and_rank.csv', aggregates)
    csv_write('round80_scores.csv', sorted([r for r in aggregates if r['attempt']==80], key=lambda r:-r['mean_score']))
    csv_write('rl_fsbo_per_task.csv', observations)
    csv_write('rl_fsbo_convergence_round100.csv', [dict(attempt=t+1, tasks=200,
        mean_score=float(full[:,t].mean()), mean_objective=float(1-full[:,t].mean())) for t in range(100)])
    csv_write('method_styles.csv', [dict(method=m, **shared.STYLE[m], line_style='solid' if shared.STYLE[m]['transfer'] else 'dotted') for m in methods])
    np.savez_compressed(OUT/'per_task_curves.npz', methods=np.asarray(methods), task_ids=tasks,
                        scores=values, ranks=ranks, rl_fsbo_full100=full)
    orpo = values[methods.index('orpo_fsbo'),:,-1]
    rl = full[:,79]
    delta = rl-orpo
    comparison = dict(rl_mean_score=float(rl.mean()), orpo_mean_score=float(orpo.mean()),
        score_gain=float(delta.mean()), score_gain_percentage_points=float(delta.mean()*100),
        relative_mean_loss_reduction_pct=float(delta.mean()/(1-orpo.mean())*100),
        rl_wins=int((delta>1e-12).sum()), orpo_wins=int((delta< -1e-12).sum()), ties=int((abs(delta)<=1e-12).sum()))
    audit = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        tasks=200, methods=methods, common_observed_attempts=80, full_rl_observations=20000,
        score='1 - best-so-far min_normalized_valid_outer; equal task weights; native fixed references; no extra rescaling or trimming',
        smoothing='Same PCHIP as standardized plot; 16 subdivisions per interval; exact at observed rounds; no overshoot',
        axis_limits=[.6,.9], style=shared.STYLE, comparison_with_orpo_round80=comparison,
        validation=dict(passed=True,successful_rl_observations=20000,all_rl_objectives_recomputed=True,
            complete_markers_verified=True,exact_same_200_tasks=True,existing_560_mean_points_unchanged=True,
            adapter_verified=True,all_rank_values_match_reference=True,finite_monotone_curves=True),
        historical_caveats=manifest.get('caveats', []), sources=sources,
        input_sha256={str(p):sha(p) for p in [source_file,SOURCE/'build_plots.py',SOURCE/'taskset_convergence_and_rank.csv',SPLIT,ADAPTER,BASELINES]},
        script_sha256=sha(Path(__file__)))
    audit['output_sha256']={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.png','.pdf','.svg','.csv','.npz')}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'README.md').write_text(f'''# TaskSet convergence including RL + FSBO

Same 200 held-out tasks, seed1, first80 observed evaluation attempts for all eight methods.
The completed RL + FSBO cycle-one model is added to the seven-method standardized
comparison. ORPO + FSBO is retained. Original curves, color assignments, solid/dotted
styles, fixed normalization references and shape-preserving PCHIP interpolation are retained.
RL + FSBO is a dark red solid line. The main score axis remains0.6–0.9; a full0–1 view
is also exported. Higher score is better.

![Updated convergence](taskset_convergence_rl_fsbo_round80.png)

Score is1 minus the best saved normalized validation objective, averaged equally
across tasks. There is no additional pooled minmax transform, trimming, task exclusion,
or padding. The common comparison stops at80 because historical BOLT/SemanticOPT
were stopped at that budget. All200 RL tasks actually completed100 evaluations;
their full curve is exported separately in rl_fsbo_convergence_round100.csv.

At round80, RL + FSBO scores{comparison['rl_mean_score']:.6f} versus
ORPO + FSBO{comparison['orpo_mean_score']:.6f}: a change of
{comparison['score_gain_percentage_points']:+.3f} percentage points in score.
RL wins on{comparison['rl_wins']} tasks, ORPO wins on{comparison['orpo_wins']},
with{comparison['ties']} ties. This is a single-seed descriptive comparison.

All20000 new successful objectives were recomputed from initial/minimum validation
loss and the saved task reference. Task IDs, protocol, seed, adapter hash, budget,
completion markers, finite monotone curves, source means, ranks and interpolation
were verified. The previous seven means are unchanged. Ranks are recomputed among
the displayed eight methods, so old rank values change when adding the new method.

The historical baseline snapshot and its recorded failures and11 audited replacement
measurements remain as previously reported. See the original source report README.
Current incomplete TOSFIT results are not included. Production files are unchanged.

Reproduce: python /root/reports/taskset_convergence_rl_fsbo_20261106/build_plot.py
''')
    print(json.dumps(dict(output=str(OUT),comparison=comparison,
        round80=sorted([r for r in aggregates if r['attempt']==80],key=lambda r:-r['mean_score'])),indent=2),flush=True)


if __name__ == '__main__':
    main()
