"""Create immutable inputs for the base-Qwen first 50 SemanticOpt query tasks."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'services'))
sys.path.insert(0, str(ROOT / 'code'))
from protocol import atomic, digest, canonical
from qwen_inference_transport import model_identity

BASE = '/root/eb-public/huggingface-models/Qwen/Qwen3.5-9B'
FSBO = ROOT.parent / 'fsbo_continual50_random50_query_peptide_20261208'
BOLT = ROOT.parent / 'bolt_online_cumulative50_qwen35_20261222'


def main():
    assert not (ROOT / 'recipe.json').exists(), 'Preparation is one-time only'
    order = json.loads((BOLT / 'task_order.json').read_text())['domains']['query']['cohorts']
    tasks = order[0]
    original = json.loads((FSBO / 'query/group1/recipe.json').read_text())
    assert tasks == original['tasks'] and len(set(tasks)) == 50
    pins = {}
    for task in tasks:
        source = FSBO / 'query/random_initialization' / task / 'complete.json'
        saved = json.loads(source.read_text())
        assert len(saved['rows']) == 50
        assert len({tuple(x['plan']) for x in saved['rows']}) == 50
        assert any(not x['censored'] for x in saved['rows'])
        for name, expected in saved['receipt_hashes'].items():
            assert digest(source.parent / name) == expected
        rows = [dict(configuration=dict(plan=x['plan']), objective=x['runtime'],
            status='timeout' if x['censored'] else 'success', censored=bool(x['censored']),
            feasible=bool(x['feasible']), initialization_provenance=dict(
                source=str(source), source_sha256=digest(source), index=i,
                measurement=x['measurement'], measured_at=x['measured_at'],
                original_provenance=x['provenance'])) for i, x in enumerate(saved['rows'])]
        path = ROOT / 'initializations' / (task + '.json')
        atomic(path, dict(task=task, source=str(source), source_sha256=digest(source),
                         source_identity=saved['identity'], rows=rows))
        pins[str(path)] = digest(path)
    identity = model_identity(BASE, None)
    # Weight shards are shared in place; retain the existing exact base weights.
    weights = {str(p): dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                           sha256=digest(p)) for p in sorted(Path(BASE).glob('*.safetensors'))}
    assert weights
    atomic(ROOT / 'operations/base_weights.json', dict(base=BASE, adapter=None, weights=weights))
    allocation = json.loads((BOLT / 'overnight/query_allocation_override.json').read_text())
    hosts = {h: allocation['hosts'][h] for h in ['LLMOptimizer4', 'LLMOptimizer5']}
    atomic(ROOT / 'allocation.json', dict(hosts=hosts, database_workers=14,
        existing_database_clusters=24, new_database_copies=0, minimum_tmpfs_free_gib=12))
    service_dir = ROOT / 'query/services'
    urls = []
    for i in range(12):
        gpu = i // 3
        urls.append(f'http://127.0.0.1:{29300+i}')
        atomic(service_dir / f'replica{i:02}.json', dict(name=f'semanticopt_base50_replica{i:02}',
            base=BASE, adapter=None, identities=[identity], cpus=[64+i], port=29300+i,
            memory_gib=25.5, max_input_tokens=15360, max_new_tokens=16384,
            prompt_cache=dict(enabled=True, max_bytes=256*2**20, min_tokens=128),
            cuda_allocator='expandable_segments:True', gpu=gpu,
            gpu_admission=dict(lock_file=str(service_dir / f'gpu{gpu}.lock'),
                shared_max_input_tokens=15360)))
    atomic(service_dir / 'broker.json', dict(name='semanticopt_base50_broker', port=29290,
        cpus=[76], identities=[identity], replicas=urls, task_affinity=True,
        journal=str(service_dir / 'requests.sqlite')))
    atomic(service_dir / 'client.json', dict(url='http://127.0.0.1:29290', identities=[identity],
        request_timeout_seconds=7200))
    batch = dict(size=10, max_requests=4, max_input_tokens=15360,
                 max_new_tokens=dict(query=16384))
    atomic(ROOT / 'batch_policy.json', batch)
    fallback = dict(enabled=True, after_candidate_pairs=5, max_random_attempts=10000,
                    distribution='connected random valid query join trees',
                    novelty='exclude initializations, completed rows, and accepted batch items')
    atomic(ROOT / 'fallback_policy.json', fallback)
    fallback['sha256'] = digest(ROOT / 'fallback_policy.json')
    recipe = dict(method='SemanticOPT', implementation='existing_direct_space_batch_SemanticOpt',
        stage='first_50_base_model_no_training', seed=42, replicas=12, replicas_per_gpu=3,
        latent_space=False, acquisition='direct_discrete_batches_with_measured_feedback',
        candidate_retries=5, generation=dict(temperature=.7, max_new_tokens=1024,
            top_p=.95, top_k=50, enable_thinking=False),
        batch_policy=batch, batch_policy_sha256=digest(ROOT/'batch_policy.json'),
        budget_policy_sha256=digest(ROOT/'batch_policy.json'), fallback=fallback,
        runtime_policy_sha256=digest(ROOT/'fallback_policy.json'),
        query_cache_policy=dict(reuse_retry_prompt=True),
        query_cache_policy_sha256=digest(ROOT/'batch_policy.json'),
        query=dict(base=BASE, adapter=None, adapter_sha256=None, identity=identity,
            test=tasks, smoke_task=tasks[0], initialization=50, proposals=750,
            rounds=75, batch_size=10, total_observations=800, timeout_seconds=50),
        registered_cohorts=order, automatic_training=False,
        scope='First 50 only; future cumulative training is staged after review',
        initialization='Exact saved FSBO fixed random50 measurements; no remeasurement')
    atomic(ROOT / 'recipe.json', recipe)
    for folder in ['code', 'services']:
        for path in (ROOT / folder).glob('*.py'):
            pins[str(path)] = digest(path)
    for name in ['recipe.json','allocation.json','operations/base_weights.json']:
        pins[str(ROOT/name)] = digest(ROOT/name)
    for path in service_dir.glob('*.json'):
        pins[str(path)] = digest(path)
    atomic(ROOT / 'identity.json', dict(files=pins, base=identity))
    print(json.dumps(dict(tasks=50, initial_observations=2500, fresh_target=37500,
        llm_replicas=12, database_workers=14, base=BASE, adapter=None)))


if __name__ == '__main__':
    main()
