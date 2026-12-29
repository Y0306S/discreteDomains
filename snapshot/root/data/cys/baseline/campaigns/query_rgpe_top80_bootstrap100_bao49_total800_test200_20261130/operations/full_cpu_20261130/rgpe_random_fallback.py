"""User-approved, budget-preserving random connected-plan batch completion."""
import hashlib
import json
import pickle
import random
import time
from pathlib import Path

OP = Path(__file__).resolve().parent
POLICY = OP / 'random_fallback_20261201' / 'policy.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy():
    value = json.loads(POLICY.read_text())
    for path, expected in value['implementation_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Random fallback implementation changed: ' + path)
    return dict(value, policy_path=str(POLICY), policy_sha256=digest(POLICY))


def write_checkpoint(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(pickle.dumps(value, protocol=4))
    temporary.replace(path)


def state_identity(runner, task, state, number, count, amendment):
    return dict(task=task, round=number, count=count,
                state_sha256=hashlib.sha256(pickle.dumps(
                    dict(rows=state['rows'], turbo=state['turbo']), protocol=4)).hexdigest(),
                recipe_sha256=digest(runner.ROOT / 'recipe.json'),
                policy_sha256=amendment['policy_sha256'])


def draw_random(runner, task, seen, rng):
    from random_plans import query_proposal
    from workload.workloads import WorkloadSpec, OracleCodec
    from oracle.oracle import plan_has_crossjoin
    definition, codec, _, _ = runner.definition(task)
    raw = query_proposal(definition, codec, rng)['plan']
    plan = runner.canonicalize(task, raw)
    plan = runner.canonicalize(task, plan, strict=True)
    if runner.plan_key(plan) in seen:
        raise ValueError('duplicate canonical plan')
    spec = WorkloadSpec.from_definition(definition, OracleCodec.Aliases)
    if plan_has_crossjoin(spec, list(plan)):
        raise ValueError('random plan has a cross join')
    return plan


def checkpoint_path(runner, task, number):
    return runner.ROOT / 'runs' / task / ('rgpe_random_fallback_%03d.pickle' % number)


def resume(runner, task, state, vae, number, cfg):
    path = checkpoint_path(runner, task, number)
    if not path.exists():
        return None
    saved = pickle.loads(path.read_bytes())
    return fill(runner, task, state, vae, number, cfg, saved=saved)


def fill(runner, task, state, vae, number, cfg, accepted=None, rejected=None,
         fit=None, telemetry=None, saved=None):
    import numpy as np
    amendment = policy()
    count = min(cfg['batch_size'], cfg['total_observations'] - len(state['rows']))
    identity = state_identity(runner, task, state, number, count, amendment)
    path = checkpoint_path(runner, task, number)
    if saved is None:
        saved = dict(identity=identity, items=list(accepted), rejected=list(rejected),
                     fit=dict(fit, acquisition=telemetry), random_draws=0,
                     seed=runner.seed_for(task, 'rgpe_random_valid_fallback', number, cfg['seed']))
        write_checkpoint(path, saved)
    if saved['identity'] != identity:
        raise ValueError('Random fallback checkpoint identity changed')
    rng = random.Random(saved['seed'])
    if saved.get('rng_state') is not None:
        rng.setstate(saved['rng_state'])
    seen = {runner.plan_key(row['plan']) for row in state['rows']}
    seen.update(runner.plan_key(item['plan']) for item in saved['items'])
    while len(saved['items']) < count and saved['random_draws'] < amendment['max_random_draws']:
        saved['random_draws'] += 1
        try:
            plan = draw_random(runner, task, seen, rng)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            saved['rejected'].append(dict(source='random_valid_fallback',
                                          draw=saved['random_draws'], error=str(exc)))
        else:
            saved['items'].append(dict(plan=plan, proposed_z=None, raw_vae_tokens=None,
                                      proposal_source='random_valid_fallback',
                                      fallback_type='random_connected_query_plan',
                                      random_seed=saved['seed'], random_draw=saved['random_draws']))
            seen.add(runner.plan_key(plan))
        saved['rng_state'] = rng.getstate()
        write_checkpoint(path, saved)
    if len(saved['items']) != count:
        raise RuntimeError('Random valid-plan fallback exhausted: %s/%s after %s draws' %
                           (len(saved['items']), count, saved['random_draws']))
    pending = [item for item in saved['items'] if item.get('proposed_z') is None]
    if pending:
        encoded = np.asarray(vae.encode([item['plan'] for item in pending]), dtype=np.float32)
        if encoded.shape != (len(pending), 64) or not np.isfinite(encoded).all():
            raise ValueError('Invalid random-plan VAE posterior means')
        for item, latent in zip(pending, encoded.tolist()):
            item['proposed_z'] = latent
    # Validate both retained acquisition proposals and random additions before SQL.
    keys = {runner.plan_key(row['plan']) for row in state['rows']}
    from workload.workloads import WorkloadSpec, OracleCodec
    from oracle.oracle import plan_has_crossjoin
    definition, _, _, _ = runner.definition(task)
    spec = WorkloadSpec.from_definition(definition, OracleCodec.Aliases)
    for item in saved['items']:
        runner.canonicalize(task, item['plan'], strict=True)
        key = runner.plan_key(item['plan'])
        if key in keys or plan_has_crossjoin(spec, list(item['plan'])):
            raise ValueError('Duplicate or invalid plan in completed fallback batch')
        keys.add(key)
    random_items = [item for item in saved['items'] if item['proposal_source'] == 'random_valid_fallback']
    saved['fit'].update(random_fallback_count=len(random_items), random_draws=saved['random_draws'],
                        random_fallback_seed=saved['seed'],
                        proposal_policy_path=str(POLICY), proposal_policy_sha256=amendment['policy_sha256'])
    write_checkpoint(path, saved)
    ledger = runner.ROOT / 'runs' / task / 'random_valid_fallback_provenance.json'
    provenance = json.loads(ledger.read_text()) if ledger.exists() else dict(task=task, rounds={})
    provenance['rounds'][str(number)] = dict(
        policy_sha256=amendment['policy_sha256'], random_plans=[item['plan'] for item in random_items],
        random_count=len(random_items), rgpe_count=count-len(random_items), at=time.time())
    runner.atomic(ledger, provenance)
    runner.atomic(runner.ROOT / 'runs' / task / 'proposal_progress.json', dict(
        task=task, round=number, accepted=count, random_fallback_count=len(random_items),
        rejected=len(saved['rejected']), at=time.time()))
    return dict(items=saved['items'], rejected=saved['rejected'], fit=saved['fit'])


def annotate_observation(runner, task, row):
    ledger = runner.ROOT / 'runs' / task / 'random_valid_fallback_provenance.json'
    if ledger.exists():
        for number, entry in json.loads(ledger.read_text())['rounds'].items():
            if any(runner.plan_key(plan) == runner.plan_key(row['plan']) for plan in entry['random_plans']):
                row.update(source_phase='random_valid_fallback', proposal_source='random_valid_fallback',
                           proposal_round=int(number), proposal_policy_sha256=entry['policy_sha256'])
                break
    return row
