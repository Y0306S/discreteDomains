"""Evaluate the pinned extra20 plans exactly once before BOLT's warm50 fit."""
import copy
import hashlib
import json
import time
from pathlib import Path
from query_data import canonicalize, definition, plan_key
from query_protocol import atomic
from single_method import observed, best


def validated_additional(task, original, cfg):
    raw = Path(cfg['additional_pool_path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == cfg['additional_pool_sha256']
    data = json.loads(raw)
    assert data['generation_only'] and data['evaluated'] is False and data['sql_evaluations'] == 0
    assert data['original_warm30_pool_sha256'] == cfg['pool_sha256']
    items = data['tasks'][task]
    assert len(original) == cfg['original_warm_start_rows'] == 30
    assert len(items) == cfg['additional_warm_evaluations'] == 20
    from workload.workloads import WorkloadSpec, OracleCodec
    from oracle.oracle import plan_has_crossjoin
    spec = WorkloadSpec.from_definition(definition(task)[0], OracleCodec.Aliases)
    seen = {plan_key(r['plan']) for r in original}
    for item in items:
        assert item['evaluated'] is False and item['validated'] and item['cross_join'] is False
        assert item['source'] in ('trained_warm_start_model', 'random_valid_fallback')
        plan = canonicalize(task, item['plan'], strict=True)
        key = plan_key(plan)
        assert key not in seen and not plan_has_crossjoin(spec, list(plan))
        seen.add(key)
    assert len(seen) == 50
    return items


def complete_warm50(journal, task, original, evaluate, cfg, folder, paused=lambda: False):
    items = validated_additional(task, original, cfg)
    state = journal.get('warm50_state', dict(rows=copy.deepcopy(original)))
    assert 30 <= len(state['rows']) <= 50 and state['rows'][:30] == original
    for i, row in enumerate(state['rows'][30:]):
        assert row['plan'] == items[i]['plan']
    for i in range(len(state['rows'])-30, 20):
        if paused():
            return None
        item = items[i]
        result = journal.once(f'measurement/warm20/{i}', dict(plan=item['plan']),
            lambda p=item['plan']: evaluate(p), measurement=True)
        row = observed(item['plan'], result, 30+i, 'warm20_'+item['source'])
        row['generation_provenance'] = copy.deepcopy(item)
        state['rows'].append(row)
        journal.put('warm50_state', state)
        atomic(Path(folder)/'progress.json', dict(task=task, stage='warm20', rows=len(state['rows']),
            attempts=i+1, new_warm_evaluations=i+1, bolt_evaluations=0, completed_rounds=0,
            best_runtime=best(state['rows']), at=time.time()))
    atomic(Path(folder)/'warm50_measured.json', dict(task=task, rows=state['rows'],
        original_observations=30, new_evaluations=20, additional_pool_sha256=cfg['additional_pool_sha256']))
    return copy.deepcopy(state['rows'])
