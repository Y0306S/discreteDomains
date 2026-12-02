"""Pure adaptive query policy. Proposal state is committed with SQL batch state.

No model, database or inference imports: callbacks preserve executed-plan identity.
"""
import copy
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Settings:
    initial_length: float = .8
    min_length: float = .1
    max_length: float = 1.6
    pool_size: int = 128
    max_probes: int = 3
    block_size: int = 10
    failure_blocks: int = 5
    success_blocks: int = 3
    improvement_fraction: float = .01
    cooldown_evaluations: int = 10
    invalid_threshold: float = .5
    duplicate_threshold: float = .5
    yield_multiplier: float = 1.2
    yield_margin: int = 2

    def __post_init__(self):
        for name in ('pool_size', 'max_probes', 'block_size', 'failure_blocks',
                     'success_blocks', 'cooldown_evaluations', 'yield_margin'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError('Expected positive integer: ' + name)
        for name in ('initial_length', 'min_length', 'max_length', 'improvement_fraction',
                     'invalid_threshold', 'duplicate_threshold', 'yield_multiplier'):
            if not math.isfinite(getattr(self, name)):
                raise ValueError('Nonfinite setting: ' + name)
        if not 0 < self.min_length <= self.initial_length <= self.max_length:
            raise ValueError('Invalid region bounds')
        if self.max_probes > 3 or self.pool_size > 5000:
            raise ValueError('At most three probes and 5000 points per probe')
        if not 0 < self.improvement_fraction < 1 or self.yield_multiplier < 1:
            raise ValueError('Invalid improvement/yield threshold')
        if not 0 <= self.invalid_threshold <= 1 or not 0 <= self.duplicate_threshold <= 1:
            raise ValueError('Invalid decoder threshold')

    @classmethod
    def from_recipe(cls, recipe):
        values = dict(recipe.get('adaptive_fsbo', {}))
        enabled = values.pop('enabled', False)
        if type(enabled) is not bool:
            raise ValueError('adaptive_fsbo.enabled must be boolean')
        return cls(**values) if enabled else None

    def identity(self):
        return asdict(self)


def new_region(settings):
    return dict(version=1, length=settings.initial_length, center_key=None,
                incumbent_key=None, center_override=None, shortfall_calls=0,
                successes=0, failures=0, block_count=0, block_best=None,
                block_incumbent=None, cooldown=0, nomination=None,
                last_committed_round=3)


def reset_feedback(region):
    region.update(successes=0, failures=0, block_count=0, block_best=None,
                  block_incumbent=None, nomination=None)


def prepare_region(region, rows, settings, key):
    result = copy.deepcopy(region)
    if result.get('version') != 1 or not settings.min_length <= result['length'] <= settings.max_length:
        raise ValueError('Invalid saved adaptive region')
    best = min((r for r in rows if not r['censored']), key=lambda r: r['runtime'])
    center = key(best['plan'])
    if result['incumbent_key'] not in (None, center):
        reset_feedback(result)
        result['cooldown'] = 0
        result['center_override'] = None
    result['incumbent_key'] = center
    result['center_key'] = result['center_override'] or center
    if not any(not r['censored'] and key(r['plan']) == result['center_key'] for r in rows):
        raise ValueError('Saved center is not a measured uncensored plan')
    return result


def diversify_center(region, rows, key):
    """Rotate among at most three distinct measured plans, fastest first.

    Canonical plan identity is used; no new uncalibrated edit/similarity gate.
    """
    candidates, seen = [], set()
    for row in sorted((r for r in rows if not r['censored']), key=lambda r:r['runtime']):
        plan_id = key(row['plan'])
        if plan_id not in seen:
            candidates.append(plan_id)
            seen.add(plan_id)
        if len(candidates) == 3:
            break
    current = region['center_key']
    if len(candidates) < 2:
        return False
    index = candidates.index(current) if current in candidates else -1
    center = candidates[(index+1) % len(candidates)]
    region['center_key'] = center
    region['center_override'] = center if center != region['incumbent_key'] else None
    region['shortfall_calls'] = 0
    region['cooldown'] = 0
    reset_feedback(region)
    return True


def feedback(region, rows_before, results, round_number, settings, key):
    """Called on a copy immediately before optimization_state's atomic commit.

    Resource failures spend SQL slots but supply no algorithmic failure label.
    A global-incumbent change from another arm resets the local outcome episode.
    """
    result = prepare_region(region, rows_before, settings, key)
    if round_number <= result['last_committed_round']:
        if round_number == result['last_committed_round']:
            return result
        raise ValueError('Out-of-order adaptive feedback')
    incumbent = min(r['runtime'] for r in rows_before if not r['censored'])
    incumbent_key = result['incumbent_key']
    for item in results:
        row = item['row']
        arm = item['actual_arm']
        status = item['status']
        exact = not row['censored']
        runtime = row['runtime']
        if not math.isfinite(runtime) or runtime <= 0:
            raise ValueError('Invalid measured runtime')
        if exact and runtime < incumbent and arm != 'fsbo':
            reset_feedback(result)
            result['cooldown'] = 0
        if arm == 'fsbo' and status in ('completed', 'timeout'):
            if (status == 'completed') != exact:
                raise ValueError('Inconsistent SQL censoring status')
            if result['cooldown']:
                result['cooldown'] -= 1
            elif result['nomination'] is None:
                if result['block_count'] == 0:
                    result['block_incumbent'] = incumbent
                result['block_count'] += 1
                if exact:
                    result['block_best'] = min(runtime, result['block_best'] or runtime)
                if result['block_count'] == settings.block_size:
                    won = (result['block_best'] is not None and
                           result['block_best'] <= result['block_incumbent'] * (1-settings.improvement_fraction))
                    result['successes'] = result['successes']+1 if won else 0
                    result['failures'] = 0 if won else result['failures']+1
                    result.update(block_count=0, block_best=None, block_incumbent=None)
                    if result['successes'] >= settings.success_blocks:
                        result['nomination'] = 'expand'
                    elif result['failures'] >= settings.failure_blocks:
                        result['nomination'] = 'shrink'
        if exact and runtime < incumbent:
            incumbent, incumbent_key = runtime, key(row['plan'])
            result['center_override'] = None
            result['center_key'] = incumbent_key
    result['incumbent_key'] = incumbent_key
    result['last_committed_round'] = round_number
    return result


def search(region, count, settings, seen, decode, canonicalize, key, rank):
    """decode(length) returns aligned dictionaries, with proposed_z retained.

    rank(plans, take) returns distinct row indices, never decoded coordinates.
    Per-radius novelty excludes history and within-pool duplicates. Cross-radius
    duplicates are removed from the acquisition union, not radius yield counts.
    """
    if type(count) is not int or not 1 <= count <= settings.pool_size:
        raise ValueError('Requested batch exceeds decoded pool')
    current = region['length']
    probes, pools, all_rejected = [], {}, []

    def probe(length):
        decoded = list(decode(length))
        if len(decoded) != settings.pool_size:
            raise ValueError('Decoder pool length mismatch')
        stats = dict(length=length, returned=len(decoded), valid=0, duplicates=0,
                     invalid=0, fallback=0, raw_samples=0, unique=0)
        accepted, local_seen = [], set(seen)
        for record in decoded:
            retries = record.get('decode_retries')
            if type(retries) is not int or not 0 <= retries <= 51 or type(record.get('fallback')) is not bool:
                raise ValueError('Decoder retry accounting is missing or invalid')
            stats['raw_samples'] += 1+retries
            reason = None
            if record['fallback']:
                stats['fallback'] += 1
                reason = 'decoder_fallback'
            else:
                try:
                    plan = canonicalize(record['plan'])
                except (ValueError, TypeError, KeyError, IndexError):
                    stats['invalid'] += 1
                    reason = 'invalid_plan'
                else:
                    stats['valid'] += 1
                    plan_id = key(plan)
                    if plan_id in local_seen:
                        stats['duplicates'] += 1
                        reason = 'duplicate_canonical_plan'
                    else:
                        local_seen.add(plan_id)
                        accepted.append(dict(record, plan=plan))
            if reason:
                all_rejected.append(dict(decoded=record, error=reason))
        stats['unique'] = len(accepted)
        probes.append(stats)
        pools[length] = accepted
        return stats

    base = probe(current)
    shrink = max(settings.min_length, current/2)
    expand = min(settings.max_length, current*2)
    invalid = (base['invalid']+base['fallback'])/base['returned'] > settings.invalid_threshold
    duplicates = base['valid'] > 0 and base['duplicates']/base['valid'] >= settings.duplicate_threshold
    nomination = region['nomination']
    nominated = shrink if nomination == 'shrink' else expand if nomination == 'expand' else None
    proposals = []
    if invalid:
        proposals.append(shrink)
    if nominated is not None:
        proposals.append(nominated)
    if duplicates:
        proposals.append(expand)
    if base['unique'] < 2*count:
        proposals.extend((shrink, expand))
    for length in proposals:
        if length not in pools and len(probes) < settings.max_probes:
            probe(length)

    required = max(count, math.ceil(settings.yield_multiplier*base['unique']),
                   base['unique']+settings.yield_margin)
    decoder_winners = [p for p in probes[1:] if p['unique'] >= required]
    selected, reason = current, 'hold'
    if decoder_winners:
        best = max(decoder_winners, key=lambda p: (p['unique'], -p['raw_samples']))
        selected, reason = best['length'], 'decoder_novel_yield'
    elif nominated != current and nominated in pools and len(pools[nominated]) >= count:
        selected, reason = nominated, 'runtime_'+nomination

    after = copy.deepcopy(region)
    # A rejected nomination is consumed, so each next attempt requires new evidence.
    if nomination is not None:
        reset_feedback(after)
    if selected != current:
        reset_feedback(after)
        after['length'] = selected
        after['cooldown'] = settings.cooldown_evaluations

    candidates, union_seen = [], set(seen)
    for pool in pools.values():
        for record in pool:
            plan_id = key(record['plan'])
            if plan_id not in union_seen:
                candidates.append(record)
                union_seen.add(plan_id)
    take = min(count, len(candidates))
    indices = list(rank([r['plan'] for r in candidates], take)) if take else []
    if (len(indices) != take or any(type(i) is not int or not 0 <= i < len(candidates) for i in indices)
            or len(set(indices)) != take):
        raise ValueError('Acquisition returned invalid or repeated row indices')
    selected_records = [candidates[i] for i in indices]
    after['shortfall_calls'] = after['shortfall_calls']+1 if take < count else 0
    after['change_center'] = selected == current and (after['shortfall_calls'] >= 3 or
        nomination == 'shrink' and current <= settings.min_length)
    return dict(plans=[r['plan'] for r in selected_records], diagnostics=dict(
        policy='adaptive_query_fsbo_v1', requested=count, accepted=take,
        accepted_decodes=selected_records, rejected_decodes=all_rejected,
        probes=probes, returned_decodes=sum(p['returned'] for p in probes),
        raw_samples=sum(p['raw_samples'] for p in probes),
        raw_sample_limit=settings.pool_size*settings.max_probes*52,
        unique_union=len(candidates), shortfall=count-take,
        region_before=copy.deepcopy(region), region_after=after,
        decision=dict(reason=reason, before=current, after=selected)))
