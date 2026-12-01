"""Append the completed stock-Qwen control to the audited TaskSet comparison."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/taskset_convergence_rl_fsbo_bora_20261106')
CAMPAIGN = Path('/root/data/cys/baseline/artifacts/taskset_base_qwen_fsbo_test200_20261117')
SHARED = Path('/root/reports/standardized_convergence_20261101/build_plots.py')
ASSETS = Path('/root/data/cys/baseline/campaigns/taskset_bora_test200_20261101/assets')
CONTROL = 'base_qwen_fsbo'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_task(task):
    path = CAMPAIGN/'test'/task/'llm_fsbo/seed1/history.json'
    raw = path.read_bytes()
    return task, path, hashlib.sha256(raw).hexdigest(), json.loads(raw)


def main():
    prior_audit = json.loads((PRIOR/'audit.json').read_text())
    assert prior_audit['validation']['passed']
    source = PRIOR/'per_task_curves.npz'
    assert sha(source) == prior_audit['output_sha256'][source.name]
    with np.load(source, allow_pickle=False) as data:
        prior_methods = list(map(str, data['methods']))
        tasks = list(map(str, data['task_ids']))
        previous = data['scores'].copy()
    assert previous.shape == (9, 200, 80)
    split = json.loads((ASSETS/'test200.json').read_text())
    assert len(set(tasks)) == 200 and set(tasks) == set(split['test'])
    assert not set(tasks).intersection(split['train'])
    refs = json.loads((ASSETS/'task_baselines.json').read_text())['tasks']
    warmstarts = json.loads((CAMPAIGN/'qwen_ws3_test200.json').read_text())
    assert set(warmstarts) == set(tasks)
    protocol = dict(training_steps=1000, eval_every_n=1000, num_replicas=1)
    common_metadata = dict(protocol=protocol, split_sha256='dbbaa58d0ac3fb3f5ca6365305da87e5a0009827df0e8dd7c64b9ea1a04a755b',
        budget=100)
    # Read a trained history for each trained method to verify control protocol identity.
    trained_metadata = {}
    for method, directory in [('orpo_fsbo','taskset_llm_fsbo_test200_20261031'),
                              ('rl_fsbo','taskset_rl_round1_fsbo_test200_20261105')]:
        path = CAMPAIGN.parent/directory/'test'/tasks[0]/'llm_fsbo/seed1/history.json'
        trained_metadata[method] = json.loads(path.read_text())['meta_info']
    # The exact FSBO identity is checked against both trained controls below.
    common_metadata['fsbo_weights_sha256'] = trained_metadata['orpo_fsbo']['fsbo_weights_sha256']
    for meta in trained_metadata.values():
        for key, value in common_metadata.items():
            assert meta[key] == value, key
    curves = np.empty((200, 80))
    sources, failures, invalid, per_task = [], [], [], []
    statuses, lengths, arms = Counter(), Counter(), Counter()
    print('Verified audited nine-method snapshot and fixed 200-task cohort.', flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = pool.map(load_task, tasks)
        for task_index, (task, path, digest, document) in enumerate(loaded):
            assert document['task_id'] == task
            meta = document['meta_info']
            for key, value in common_metadata.items():
                assert meta[key] == value, (task, key)
            assert meta['model_mode'] == 'base' and meta['adapter_sha256'] is None
            assert meta['dummy'] is False and meta['seed'] == 1 and meta['n_warm_start'] == 3
            assert meta['objective_metric'] == 'min_normalized_valid_outer'
            assert meta['inference']['model_identity_sha256'] == '16b50c7eaa05ff73b882645acb033987fb92db846bce0319ce878256cf8d45c0'
            observations = document['observations']
            assert len(observations) >= 80, (task, len(observations))
            lengths[len(observations)] += 1
            best = 1.0
            for attempt, row in enumerate(observations[:80], 1):
                extra = row['extra_info']
                assert extra['selection']['round'] == attempt, (task, attempt)
                if attempt <= 3:
                    assert extra['source'] == 'llm_warm_start'
                    assert row['config'] == warmstarts[task][attempt-1], (task, attempt, 'warmstart')
                arms[extra.get('selected_arm', extra.get('source', 'unknown'))] += 1
                objective = row['objectives'][0]
                status = 'success' if row['trial_state'] == 0 else 'failure'
                if status == 'success':
                    assert isinstance(objective, (int, float)) and math.isfinite(objective) and 0 <= objective <= 1
                    info = extra['info']
                    assert info['protocol'] == protocol and info['objective_metric'] == 'min_normalized_valid_outer'
                    assert info['replicas_ok'] == info['replicas_total'] == 1
                    reference = info['best_val_reference']
                    assert math.isclose(reference, refs[task]['best_val'], rel_tol=0, abs_tol=1e-10)
                    initial, minimum = info['mean_init_valid_outer'], info['mean_min_valid_outer']
                    raw = [initial, minimum, reference]
                    raw.extend(d.get(k) for d in info['replica_details']
                               for k in ('init_valid_outer','min_valid_outer','best_val_reference'))
                    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw):
                        status = 'invalid_raw_measurement'
                        invalid.append(dict(task=task, attempt=attempt, recorded_objective=objective,
                            reason='Nonfinite raw validation loss excluded; evaluation still consumes budget.'))
                    else:
                        expected = 1.0 if initial <= reference else min(1., max(0., (minimum-reference)/(initial-reference)))
                        assert math.isclose(expected, objective, rel_tol=1e-10, abs_tol=1e-12), (task, attempt)
                        assert math.isclose(objective, info['min_normalized_valid_outer'], rel_tol=0, abs_tol=1e-12)
                        best = min(best, objective)
                if status != 'success':
                    failures.append(dict(task=task, attempt=attempt, status=status))
                statuses[status] += 1
                curves[task_index, attempt-1] = 1-best
                per_task.append(dict(task=task, attempt=attempt, status=status,
                    objective=objective if status == 'success' else None, best_score=1-best))
            marker = CAMPAIGN/'dispatch'/(task+'.done.json')
            sources.append(dict(task=task, path=str(path), sha256=digest, observations=len(observations),
                                dispatch_done_exists=marker.exists()))
    print(f'Validated all 200 stock-Qwen histories: {dict(statuses)}; lengths {dict(lengths)}.', flush=True)
    methods = prior_methods + [CONTROL]
    scores = np.concatenate([previous, curves[None]], axis=0)
    assert np.isfinite(scores).all() and (np.diff(scores, axis=2) >= -1e-12).all()
    np.testing.assert_array_equal(scores[:9], previous)
    spec = importlib.util.spec_from_file_location('shared', SHARED)
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.OUT = OUT
    shared.STYLE['rl_fsbo'] = dict(label='RL + FSBO (cycle 1)', color='#B2182B', transfer=True)
    shared.STYLE[CONTROL] = dict(label='Stock Qwen + FSBO', color='#56B4E9', transfer=True)
    ranks = shared.per_task_ranks(scores)
    means, mean_ranks = scores.mean(axis=1), ranks.mean(axis=1)
    for i, method in enumerate(methods):
        np.testing.assert_allclose(means[i], [math.fsum(scores[i,:,t])/200 for t in range(80)], rtol=0, atol=1e-12)
        if method in prior_methods:
            assert shared.STYLE[method]['color'] == prior_audit['style'][method]['color']
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False,
        'axes.spines.right':False, 'pdf.fonttype':42, 'svg.fonttype':'none'})

    def draw(filename, selected, limits, rank=False):
        fig, ax = plt.subplots(figsize=(12.8, 8.3), facecolor='white')
        for method in selected:
            i = methods.index(method)
            values = mean_ranks[i] if rank else means[i]
            x, y = shared.interpolate(values)
            style = shared.STYLE[method]
            ax.plot(x, y, color=style['color'], linestyle='-' if style['transfer'] else ':',
                linewidth=2.5, label=f"{style['label']}  {values[-1]:.3f}")
        ax.set(xlim=(1,80), ylim=(10.2,.8) if rank else limits,
            xlabel='Evaluation attempts per task (includes 3 warm starts)',
            ylabel='Average rank (lower is better)' if rank else 'Mean normalized best-so-far score (higher is better)')
        ax.set_xticks([1,10,20,40,60,80])
        if rank: ax.set_yticks(np.arange(1,11))
        ax.grid(axis='y', alpha=.18)
        fig.suptitle('TaskSet average rank' if rank else 'TaskSet convergence', fontsize=20, weight='bold', y=.97)
        fig.text(.5,.92,'Same 200 held-out tasks · seed 1 · 80 observed evaluation attempts',ha='center',color='#555555')
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5,.07),
            ncol=3, frameon=False, fontsize=10, title='Average rank at attempt 80' if rank else 'Score at attempt 80')
        note = ('Ranks recomputed among all 10 methods; ties share rank.' if rank else
                'Equal task weights; PCHIP interpolation preserves every observed point.')
        fig.text(.5,.018,note+'\nSolid: transfer / pretrained knowledge · dotted: no cross-task transfer',
            ha='center',fontsize=9,color='#555555')
        fig.subplots_adjust(left=.10, right=.975, top=.87, bottom=.31 if len(selected)>3 else .24)
        for ext in ('png','pdf','svg'):
            fig.savefig(OUT/f'{filename}.{ext}', dpi=200)
        plt.close(fig)

    draw('taskset_convergence_with_stock_qwen_round80', methods, (.6,.9))
    draw('taskset_convergence_with_stock_qwen_round80_full_range', methods, (0.,1.))
    draw('taskset_training_comparison_round80', [CONTROL,'orpo_fsbo','rl_fsbo'], (.6,.9))
    draw('taskset_average_rank_with_stock_qwen_round80', methods, None, rank=True)
    aggregate = [dict(method=m, label=shared.STYLE[m]['label'], attempt=t+1, tasks=200,
        mean_score=float(means[i,t]), mean_objective=float(1-means[i,t]), average_rank=float(mean_ranks[i,t]))
        for i,m in enumerate(methods) for t in range(80)]
    final = sorted([r for r in aggregate if r['attempt']==80],key=lambda r:-r['mean_score'])
    paired = []
    for method in ('orpo_fsbo','rl_fsbo'):
        i = methods.index(method)
        for stage in (3,8,20,40,80):
            delta = scores[i,:,stage-1]-curves[:,stage-1]
            wins, losses = int((delta>1e-9).sum()), int((delta < -1e-9).sum())
            paired.append(dict(method=method, attempt=stage, tasks=200, trained_wins=wins,
                stock_qwen_wins=losses, ties=200-wins-losses, mean_trained_minus_stock_score=float(delta.mean())))
    write_csv('convergence_and_rank.csv', aggregate)
    write_csv('round80_scores.csv', final)
    write_csv('trained_vs_stock_paired.csv', paired)
    write_csv('stock_qwen_per_task.csv', per_task)
    write_csv('method_styles.csv', [dict(method=m, **shared.STYLE[m]) for m in methods])
    np.savez_compressed(OUT/'per_task_curves.npz', methods=np.asarray(methods), task_ids=np.asarray(tasks), scores=scores, ranks=ranks)
    audit = dict(generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        tasks=200, methods=methods, common_observed_attempts=80, warmstarts_count_toward_budget=3,
        stock_qwen_recorded_lengths=dict(lengths), stock_qwen_statuses_first80=dict(statuses),
        stock_qwen_arm_counts=dict(arms), failures=failures, invalid_raw_measurements=invalid,
        score='1 - native best-so-far min_normalized_valid_outer; equal task weights; higher is better',
        control='Stock Qwen/Qwen3.5-9B replaces both trained warm-start and proposal LLMs; FSBO/retrieval/hybrid retained; explicit no-thinking template.',
        smoothing='Existing PCHIP interpolation with 16 subdivisions per interval; every measured aggregate retained.',
        validation=dict(passed=True, same_200_tasks=True, all_tasks_observed_through80=True,
            no_missing_round_padding=True, all_nine_prior_curves_bitwise_unchanged=True,
            control_warmstarts_match_campaign=True, all_valid_control_objectives_recomputed=True,
            raw_nonfinite_measurements_excluded=True, all_ten_ranks_recomputed=True,
            exact_existing_method_colors=True),
        historical_caveats=prior_audit['historical_caveats'],
        caveats='Single seed per task; attempted evaluations consume budget even on failure. ToSFiT 20-task subset excluded from this 200-task comparison. Saved lengths above 80 are truncated for comparison, never padded.',
        stock_qwen_sources=sources,
        input_sha256={str(p):sha(p) for p in (source, PRIOR/'audit.json', SHARED, ASSETS/'test200.json',
            ASSETS/'task_baselines.json', CAMPAIGN/'qwen_ws3_test200.json', CAMPAIGN/'inference_identity0.json')},
        script_sha256=sha(Path(__file__)))
    audit['output_sha256'] = {p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.png','.pdf','.svg','.csv','.npz')}
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    table = '\n'.join(f"| {r['label']} | {r['mean_score']:.6f} | {r['average_rank']:.4f} |" for r in final)
    (OUT/'README.md').write_text(f'''# Updated TaskSet convergence

Generated {audit['generated_at']}.

All ten methods use the same 200 held-out tasks, seed 1, and the first 80
observed evaluation attempts, including three warm starts. Each evaluation
uses 1,000 inner training steps and one replica. The stock-Qwen campaign
is complete at this cutoff for all 200 tasks. Later observations are retained
in their original histories and excluded from this common-budget comparison.

![Updated comparison](taskset_convergence_with_stock_qwen_round80.png)

| Method | Score at 80 (higher is better) | Rank among 10 (lower is better) |
| --- | ---: | ---: |
{table}

Stock Qwen + FSBO replaces both the trained warm-start and proposal LLMs with
stock Qwen/Qwen3.5-9B. FSBO, retrieval, and hybrid search remain enabled; this
is a control of LLM training, not an LLM-only search method.

The nine existing curves are bitwise unchanged. Their colors and the original
shape-preserving PCHIP interpolation are retained. Ranks are recomputed among
all ten displayed methods. Score is 1 minus the native normalized validation
objective; it is not MIC and has no new cross-method normalization.

Failures consume budget and retain the previous incumbent. Successful control
objectives are checked against finite raw initial/minimum/reference losses.
There are {len(invalid)} invalid raw control measurements excluded from incumbent updates.
Historical caveat: {prior_audit['historical_caveats']}

This is one seed per task. ToSFiT's separate 20-task subset is excluded.
See audit.json for input/output hashes, validation, and source snapshots;
convergence_and_rank.csv for all measured aggregate points;
trained_vs_stock_paired.csv for paired comparisons at evaluations 3/8/20/40/80.
The full-range and focused training-comparison figures are also provided.
''')
    print(json.dumps(dict(final_scores=final, paired_at80=[p for p in paired if p['attempt']==80],
        invalid_raw=len(invalid), failures=len(failures)), indent=2), flush=True)


if __name__ == '__main__':
    main()
