"""Fresh stock-Qwen warm30; bounded random-valid completion without old scores."""
import json
import random
from query_data import definition, plan_key
from random_plans import query_proposal
from single_method import seed_for, novel, observed, best, IncompletePool
from method import SafePause


def warm_start(journal, task, recipe, generate, evaluate, paused=lambda: False):
    state = journal.get('warm_state', dict(rows=[], attempts=0, rejected=[]))
    cfg = recipe['warm_start']
    seen = {plan_key(r['plan']) for r in state['rows']}
    while len(state['rows']) < cfg['count'] and state['attempts'] < cfg['maximum_samples']:
        if paused(): raise SafePause('Paused at warm generation boundary')
        i = state['attempts']
        req = dict(stage='warm_start', task=task, attempt=i,
                   seed=seed_for(task, 'stock_qwen_warm', i, recipe['seed']))
        reply = journal.once(f'generation/{i}', req, lambda: generate(req))
        try:
            plan = novel(reply['text'], task, seen)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            state['rejected'].append(dict(attempt=i, error=str(exc), text=reply['text']))
        else:
            if paused(): raise SafePause('Paused before warm SQL')
            result = journal.once(f'measurement/{i}', dict(plan=plan),
                                  lambda: evaluate(plan), measurement=True)
            row = observed(plan, result, len(state['rows']), 'stock_qwen_warm')
            row['provenance'] = dict(temperature=.9, generation_attempt=i,
                                     historical_measurements_reused=False)
            state['rows'].append(row)
            seen.add(plan_key(plan))
        state['attempts'] += 1
        journal.put('warm_state', state)
        journal.progress(state, 'warm30')
    if len(state['rows']) < cfg['count']:
        def choose():
            d, codec, _, _ = definition(task)
            rng = random.Random(seed_for(task, 'stock_warm_random', recipe['seed']))
            plans = []
            keys = set(seen)
            for _ in range(10000):
                try: plan = novel(json.dumps(query_proposal(d, codec, rng)), task, keys)
                except (ValueError, TypeError, KeyError, IndexError): continue
                plans.append(plan)
                keys.add(plan_key(plan))
                if len(plans) == cfg['count']-len(state['rows']): return plans
            raise IncompletePool('Random-valid warm proposal limit exhausted')
        plans = journal.once('fallback_plans', dict(task=task, kind='random_valid_no_old_scores'), choose)
        for slot, plan in enumerate(plans):
            if plan_key(plan) in seen: continue
            if paused(): raise SafePause('Paused before random warm SQL')
            result = journal.once(f'fallback_measurement/{slot}', dict(plan=plan),
                                  lambda: evaluate(plan), measurement=True)
            state['rows'].append(observed(plan, result, len(state['rows']), 'warm_random'))
            seen.add(plan_key(plan))
            journal.put('warm_state', state)
            journal.progress(state, 'warm30')
    if len(state['rows']) != cfg['count'] or best(state['rows']) is None:
        raise IncompletePool('Warm30 lacks an uncensored incumbent')
    return state
