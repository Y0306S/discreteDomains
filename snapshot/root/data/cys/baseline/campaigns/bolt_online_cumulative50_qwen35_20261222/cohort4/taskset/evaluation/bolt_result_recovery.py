"""Campaign-local recovery of measured, uncommitted TaskSet evaluations."""
import hashlib
import json
import math

from result_integrity import prepare_result


def recover_result(adapter, config, store):
    """Only reuse a unique, unused artifact matching the exact decoded proposal."""
    from mindware.domains.dlhpo import taskset_oracle as oracle
    payload = adapter.decode(config)
    used = {r['evaluation'].get('info', {}).get('opt_name') for r in store.rows()}
    root = adapter.oracle_work_dir
    candidates = []
    for path in (root / 'custom_opts').glob('*.json'):
        if path.stem in used:
            continue
        saved = json.loads(path.read_text())
        if saved.get(path.stem) != [payload['hyperparameters'], payload['optimizer_family']]:
            continue
        result_path = root / 'train_inner' / adapter.task_id() / path.stem / '1000' / '0' / 'result'
        if result_path.is_file():
            curves = json.loads(result_path.read_text())
            if set(curves) == {'0', '1000'} and all(len(v) == 4 for v in curves.values()):
                candidates.append((path, result_path, curves))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise RuntimeError('Ambiguous uncommitted oracle artifacts; manual review required')
    path, result_path, curves = candidates[0]
    wrapper = oracle._load_wrapper()
    best, baseline = oracle.load_task_baseline(adapter.task_id(), adapter.baseline_cache)
    scores = wrapper['score_replica_curve'](curves, best)
    scores['min_normalized_valid_outer'] = wrapper['normalize_valid_outer_value'](
        scores['min_valid_outer'], scores['init_valid_outer'], best)
    agg = wrapper['aggregate_replica_scores']([scores])
    metric = adapter.objective_metric
    objective = float(agg.get(metric, float('nan')))
    feasible = math.isfinite(objective)
    info = dict(oracle='train_inner', opt_name=path.stem, best_val_reference=best,
        baseline=baseline, objective_metric=metric,
        mean_normalized_valid_outer=agg.get('mean_normalized_valid_outer'),
        min_normalized_valid_outer=agg.get('min_normalized_valid_outer'),
        mean_final_test_loss=agg.get('final_test_loss'),
        mean_init_valid_outer=agg.get('init_valid_outer'),
        mean_min_valid_outer=agg.get('min_valid_outer'), replicas_ok=1, replicas_total=1,
        replica_details=[dict(replica=0, status='ok', **scores)],
        protocol=dict(training_steps=1000, eval_every_n=1000, num_replicas=1))
    return prepare_result(dict(status='success' if feasible else 'failure',
        objective=objective if feasible else 1e10, info=info,
        recovery=dict(source=str(result_path), sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
                      reason='measured result not committed by previous worker')))
