"""Compare RL-v14 with completed baselines on an identical completed cohort."""

import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np


OUT = Path(__file__).resolve().parent
PRIOR = Path('/root/reports/ml_convergence_20261008_fsbo')
RL = Path('/root/blockdata/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_rationale_20261007')
SEM = Path('/root/data/cys/baseline/campaigns/ml_semanticopt_132_20261005')
BENCH = RL / 'code/examples/benchmark'
REFERENCE = Path('/root/blockdata/llmoptimizer_benchmark/examples/benchmark/plot_mltest20_algo40_avg_rank.py')
csv.field_size_limit(2**30)
sys.path.insert(0, str(BENCH))
import ml_run_archive as archive

spec = importlib.util.spec_from_file_location('reference', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

LABELS = {
    'rl_v14': 'RL-v14 (LLM+RGPE)', 'ckpt32_previous': 'ckpt32 previous',
    'ckpt32_rgpe': 'ckpt32 LLM+RGPE', 'ckpt32': 'ckpt32 retry5',
    'fsbo_minmax': 'FSBO min-max', 'fsbo': 'FSBO original', 'rgpe': 'RGPE',
    'tpe': 'TPE', 'bolt_ml': 'BOLT ML', 'lolbo': 'LOLBO',
    'random_search': 'Random search',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def campaign(root, expected_method, sources):
    index = json.loads((root / 'task_index.json').read_text())
    manifest = json.loads((root / 'tasks_132.json').read_text())
    expected_ids = {archive.task_key(task) for task in manifest}
    assert len(index['tasks']) == len(expected_ids)
    assert {r['task_id'] for r in index['tasks']} == expected_ids
    result, statuses = {}, Counter()
    for record in index['tasks']:
        # A host that has finished can leave the global index behind the other host.
        progress = archive.load_json(root / 'sessions' / expected_method / record['task_id'] / 'progress.json', {})
        if not progress.get('budget_exhausted') or progress.get('attempts') != 100:
            continue
        record = dict(record, **{key: progress[key] for key in
            ('attempts', 'successful', 'failed', 'status', 'trajectory')})
        if record['attempts'] != 100 or record['status'] not in ('complete', 'complete_with_failures'):
            continue
        assert record['method'] == expected_method and record.get('seed', 1) == 1
        with archive.open_text(record['trajectory'], newline='') as stream:
            text = stream.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        assert [int(r['iter_idx']) for r in rows] == list(range(100)), record['task_id']
        values = np.asarray([float(r['perf']) for r in rows])
        state = [r['evaluation_status'] for r in rows]
        assert set(state) <= {'SUCCESS', 'TIMEOUT', 'FAILED', 'ERROR'}
        successful = np.asarray([s == 'SUCCESS' for s in state])
        assert np.isfinite(values[successful]).all()
        assert np.isneginf(values[~successful]).all()
        assert successful.sum() == record['successful']
        assert (~successful).sum() == record['failed']
        valid = values[successful]
        assert ((valid >= 0) & (valid <= 1)).all() if record['task_id'].startswith('cls/') else (valid <= 0).all()
        assert all(r['algorithm'] == record['task_id'].split('/')[-1] for r in rows)
        assert np.allclose(np.maximum.accumulate(values), [float(r['best_so_far']) for r in rows], rtol=1e-12, atol=1e-12)
        result[record['task_id']] = values
        statuses.update(state)
        sources.append({**record, 'trajectory_sha256': digest(text.encode())})
    return result, dict(statuses), index


def score(perf, methods, keys):
    measured = np.asarray([[perf[m][k] for k in keys] for m in methods])
    best = np.maximum.accumulate(measured, axis=2)
    norm, ranks = np.zeros_like(best), np.zeros_like(best)
    for i, key in enumerate(keys):
        pool = measured[:, i, :][np.isfinite(measured[:, i, :])].tolist()
        for t in range(100):
            scores = {m: best[j, i, t] for j, m in enumerate(methods)}
            n = reference.normalize_from_pooled_drop_worst(scores, pool, drop_worst_frac=.2)
            r = reference.task_ranks(scores)
            for j, m in enumerate(methods):
                norm[j, i, t], ranks[j, i, t] = n[m], r[m]
    assert np.isfinite(norm).all() and ((norm >= 0) & (norm <= 1)).all()
    assert (np.diff(norm, axis=2) >= -1e-12).all()
    assert np.allclose(ranks.sum(axis=0), len(methods) * (len(methods) + 1) / 2)
    return measured, best, norm, ranks


def main():
    prior_audit = json.loads((PRIOR / 'audit.json').read_text())
    protocol = json.loads((RL / 'protocol.json').read_text())
    assert digest(REFERENCE.read_bytes()) == prior_audit['reference_script_sha256']
    assert protocol['manifest_sha256'] == prior_audit['manifest_sha256']
    assert protocol['seed'] == 1
    perf = defaultdict(dict)
    with (PRIOR / 'normalized_task_curves.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            perf[row['method']].setdefault(row['task_id'], [None] * 100)[int(row['trial']) - 1] = float(row['measured_perf'])
    prior_methods = list(prior_audit['methods'])
    all_keys = sorted(perf[prior_methods[0]])
    assert len(all_keys) == 132 and all(set(perf[m]) == set(all_keys) for m in prior_methods)
    _, _, old_norm, old_rank = score(perf, prior_methods, all_keys)
    with (PRIOR / 'final_scores.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            i = prior_methods.index(row['method'])
            assert abs(old_norm[i, :, -1].mean() - float(row['mean_norm'])) < 1e-10
            assert abs(old_rank[i, :, -1].mean() - float(row['avg_rank'])) < 1e-10
    print('Reproduced all ten published final scores and average ranks.', flush=True)
    sources = []
    perf['rl_v14'], statuses, index = campaign(RL, 'ckpt32', sources)
    keys = sorted(perf['rl_v14'])
    assert set(keys) <= set(all_keys)
    methods = ['rl_v14'] + prior_methods
    measured, best, norm, ranks = score(perf, methods, keys)
    cls = np.asarray([k.startswith('cls/') for k in keys])
    final, curves, head, task_rows, algorithms = [], [], [], [], []
    rng = np.random.default_rng(1)
    # Resample datasets together because different algorithms share a dataset.
    datasets = sorted({k.split('/')[1] for k in keys})
    groups = [[i for i, k in enumerate(keys) if k.split('/')[1] == d] for d in datasets]
    bootstrap = rng.integers(len(groups), size=(4000, len(groups)))
    for j, method in enumerate(methods):
        final.append(dict(method=method, tasks=len(keys), mean_norm=float(norm[j, :, -1].mean()),
            avg_rank=float(ranks[j, :, -1].mean()), mean_cls_norm=float(norm[j, cls, -1].mean()),
            mean_rgs_norm=float(norm[j, ~cls, -1].mean()),
            **{f'mean_norm_at_{t}': float(norm[j, :, t-1].mean()) for t in (3, 8, 10, 20, 25, 50, 75, 100)}))
        for t in range(100):
            curves.append(dict(method=method, trial=t+1, tasks=len(keys),
                mean_norm=float(norm[j, :, t].mean()), avg_rank=float(ranks[j, :, t].mean())))
        for i, key in enumerate(keys):
            task_rows.append(dict(method=method, task_id=key, final_best=float(best[j, i, -1]),
                normalized_final=float(norm[j, i, -1]), final_rank=float(ranks[j, i, -1])))
        if j:
            difference = best[0, :, -1] - best[j, :, -1]
            normalized_difference = norm[0, :, -1] - norm[j, :, -1]
            sums = np.asarray([normalized_difference[g].sum() for g in groups])
            counts = np.asarray([len(g) for g in groups])
            samples = sums[bootstrap].sum(axis=1) / counts[bootstrap].sum(axis=1)
            head.append(dict(other_method=method, tasks=len(keys), rl_wins=int((difference > 1e-12).sum()),
                ties=int((np.abs(difference) <= 1e-12).sum()), rl_losses=int((difference < -1e-12).sum()),
                mean_normalized_difference=float(normalized_difference.mean()),
                bootstrap_95_low=float(np.quantile(samples, .025)), bootstrap_95_high=float(np.quantile(samples, .975))))
    for algorithm in sorted({k.split('/')[-1] for k in keys}):
        mask = np.asarray([k.endswith('/' + algorithm) for k in keys])
        for j, method in enumerate(methods):
            algorithms.append(dict(algorithm=algorithm, method=method, tasks=int(mask.sum()),
                mean_norm=float(norm[j, mask, -1].mean()), avg_rank=float(ranks[j, mask, -1].mean())))
    final.sort(key=lambda row: -row['mean_norm'])
    for name, rows in [('final_scores.csv', final), ('convergence_by_trial.csv', curves),
                       ('head_to_head.csv', head), ('per_task.csv', task_rows), ('by_algorithm.csv', algorithms)]:
        save_csv(name, rows)
    sem_sources = []
    semantic, sem_status, _ = campaign(SEM, 'semanticopt', sem_sources)
    common = sorted(set(keys) & set(semantic))
    sem_pair = None
    if common:
        perf['semanticopt'] = semantic
        _, sem_best, sem_norm, _ = score(perf, methods + ['semanticopt'], common)
        difference = sem_best[0, :, -1] - sem_best[-1, :, -1]
        sem_pair = dict(tasks=len(common), rl_mean_norm=float(sem_norm[0, :, -1].mean()),
            semanticopt_mean_norm=float(sem_norm[-1, :, -1].mean()), rl_wins=int((difference > 1e-12).sum()),
            ties=int((np.abs(difference) <= 1e-12).sum()), rl_losses=int((difference < -1e-12).sum()))
    generated = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    audit = dict(generated_at=generated, tasks=len(keys), classification_tasks=int(cls.sum()),
        regression_tasks=int((~cls).sum()), distinct_datasets=len(datasets), methods=methods,
        prior_scores_reproduced=True, rl_status_counts=statuses, completed_task_ids=keys,
        excluded_task_ids=sorted(set(all_keys)-set(keys)), rl_adapter=protocol['adapter'],
        rl_adapter_sha256=protocol['adapter_sha256'], rl_sources=sources, semanticopt_sources=sem_sources,
        semanticopt_common_comparison=sem_pair, reference_sha256=digest(REFERENCE.read_bytes()),
        baseline_data_sha256=digest((PRIOR/'normalized_task_curves.csv').read_bytes()),
        seed=1, attempts_per_task=100, pool='all 11 methods, all finite attempts per included task',
        weighting='equal weight per included task', drop_worst_fraction=.2,
        bootstrap='4000 paired dataset-cluster resamples, descriptive intervals, no multiple-test correction')
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    table = '\n'.join(f"| {LABELS[r['method']]} | {r['mean_norm']:.6f} | {r['avg_rank']:.3f} |" for r in final)
    (OUT/'README.md').write_text(f'''# RL-v14 Interim Comparison

Generated {generated}. Same {len(keys)} tasks and 100 actual evaluation attempts
for every method: {cls.sum()} classification, {(~cls).sum()} regression, {len(datasets)} datasets.
Each included task has equal weight. Pools include all 11 methods' finite scores,
drop the worst 20%, and scale the raw incumbent. Adding RL changes every method's
scale, so these scores are not directly comparable to the full 132-task report.

| Method | Mean normalized score | Average rank |
|---|---:|---:|
{table}

Timeouts and failures count toward 100 and retain the previous incumbent.
This is a completion-selected, single-seed subset; unfinished tasks may change
the result. Older methods used differing evaluation timeouts. Old ckpt32 results
retain their training-lineage qualification. The ORPO parent comparison has not
run, so this comparison does not isolate the causal benefit of RL training.

The ten-method published final scores/ranks were reproduced before comparison.
New trajectories passed membership, seed, attempt sequence, score direction,
status-count and incumbent checks. Head-to-head intervals resample whole datasets.
SemanticOpt uses its separately reported common completed subset, not this table.
''')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    displayed = ['rl_v14','fsbo_minmax','ckpt32_previous','ckpt32_rgpe','rgpe','tpe','ckpt32']
    colors = ['#b22222','#d27a17','#355c9a','#20837b','#7459a3','#606060','#738b37']
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, color in zip(displayed, colors):
        j = methods.index(method)
        ax.plot(range(1, 101), norm[j].mean(axis=0), color=color,
                linewidth=2.8 if method == 'rl_v14' else 1.6, label=LABELS[method])
    ax.set(xlabel='Actual evaluation attempts', ylabel='Mean normalized incumbent',
        title=f'RL-v14 interim: identical {len(keys)} completed tasks', xlim=(1,100), ylim=(0,1.02))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False,fontsize=9)
    fig.text(.5,.01,f'{cls.sum()} classification + {(~cls).sum()} regression | Equal task weights | Provisional subset',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,1))
    fig.savefig(OUT/'convergence.png',dpi=170)
    plt.close(fig)
    print(json.dumps(dict(generated_at=generated,tasks=len(keys),classification=int(cls.sum()),
        regression=int((~cls).sum()),table=final,head_to_head=head,semanticopt=sem_pair),indent=2))


if __name__ == '__main__':
    main()
