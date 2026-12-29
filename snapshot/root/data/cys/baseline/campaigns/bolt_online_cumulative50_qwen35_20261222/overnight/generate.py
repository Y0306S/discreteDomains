#!/usr/bin/env python3
"""Task-locked generation, with every raw model response committed before use."""
import argparse
import json
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

from common import *


def configuration_key(config):
    return json.dumps(dict(config), sort_keys=True, separators=(',', ':'), allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', choices=['query', 'taskset'], required=True)
    parser.add_argument('--cohort', type=int, required=True)
    parser.add_argument('--worker', type=int, required=True)
    args = parser.parse_args()
    out = generation(args.domain, args.cohort)
    out.mkdir(parents=True, exist_ok=True)
    trained = read(stage_root(args.domain, args.cohort - 1) / 'TRAINED.json')
    assert trained['epoch'] == 5 and trained['base_model'] == BASE
    sys.path.insert(0, str(OLD / 'code'))
    sys.path.insert(0, str(ROOT))
    from hf_qwen_client import HuggingFaceQwenClient
    import torch
    torch.set_num_threads(1)
    client = HuggingFaceQwenClient(trained['model'], temperature=.9 if args.domain == 'query' else 1.,
        max_new_tokens=1024 if args.domain == 'query' else 512, top_p=.9, top_k=50, enable_thinking=False)
    client.max_input_tokens = 16384
    if args.domain == 'query':
        sys.path.insert(0, '/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
        sys.path.append('/root/data/cys/baseline/campaigns/query_our_fsbo_test200_20261116/batch_code')
        from generate_online import validate
        from online_prompts import query_messages
        import query_data
        from random_plans import query_proposal
        cfg = read(QUERY_TEMPLATE / 'recipe.json')
        original = read(cfg['pool_path'])['tasks']
    else:
        from ConfigSpace import Configuration
        from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
        from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
        from bolt_prompt import build_messages
        profiles = read(OLD / 'assets/task_specs.json')
        space = cs_from_spec(read(OLD / 'assets/schema.json'))
    for task in cohort_tasks(args.domain, args.cohort):
        if (OPS / 'PAUSE').exists():
            return
        target = out / (task + '.json')
        if target.exists():
            continue
        try:
            lease = lock(out / (task + '.lock'))
        except BlockingIOError:
            continue
        with lease:
            if target.exists():
                continue
            if args.domain == 'query':
                messages = query_messages(task, query_data.task_description(task), [])[:2]
                seen = {query_data.plan_key(row['plan']) for row in original[task]}
                assert len(seen) == 30
                count, cap = 20, 200
            else:
                profile = profiles[task]
                messages = build_messages(task, {'task_family': profile['task_family'],
                    'spec': profile['task_spec']}, space, {})[:-1]
                resolver = StrictRecommendationResolver(space, GPTConfigurationExtractor(
                    max_tokens=2048, timeout=60, max_calls=1, budget_path=out / (task + '.extractor.json')),
                    default_on_error=True)
                count, cap = 10, 200
                seen = set()
            db = sqlite3.connect(out / (task + '.sqlite'), timeout=120)
            try:
                db.execute('PRAGMA synchronous=FULL')
                db.execute('CREATE TABLE IF NOT EXISTS samples (attempt INTEGER PRIMARY KEY, raw_text TEXT NOT NULL, seed INTEGER NOT NULL, resolved TEXT)')
                db.commit()
                items = []
                for attempt in range(cap):
                    if len(items) == count:
                        break
                    if (OPS / 'PAUSE').exists():
                        return
                    saved = db.execute('SELECT raw_text,seed,resolved FROM samples WHERE attempt=?', (attempt,)).fetchone()
                    seed = int.from_bytes(__import__('hashlib').sha256(
                        f'{args.domain}:{args.cohort}:{task}:{attempt}'.encode()).digest()[:7], 'big')
                    if saved is None:
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        text = client.complete_messages(messages, use_s1b_template=False)
                        with db:
                            db.execute('INSERT INTO samples VALUES (?,?,?,NULL)', (attempt, text, seed))
                    else:
                        text, old_seed, resolved = saved
                        assert seed == old_seed
                        if resolved is not None:
                            row = json.loads(resolved)
                            if row.get('accepted'):
                                item = row['item']
                                if args.domain == 'query':
                                    _, key = validate('query', task, json.dumps({'plan':item['plan']}))
                                else:
                                    space.check_configuration(Configuration(space, values=item['config']))
                                    key = configuration_key(item['config'])
                                assert key not in seen
                                seen.add(key)
                                items.append(item)
                            continue
                    try:
                        if args.domain == 'query':
                            value, key = validate('query', task, text)
                            if key in seen:
                                raise ValueError('duplicate')
                            seen.add(key)
                            item = dict(value, source='trained_warm_start_model', attempt=attempt,
                                        seed=seed, raw_text=text, evaluated=False)
                        else:
                            config = dict(resolver.resolve(text))
                            space.check_configuration(Configuration(space, values=config))
                            if resolver.last_record.get('fallback') == 'configspace_default':
                                raise ValueError('no usable model assignments; resolver default rejected')
                            key = configuration_key(config)
                            if key in seen:
                                raise ValueError('duplicate')
                            seen.add(key)
                            item = dict(index=len(items) + 1, config=config, raw_text=text,
                                repair=resolver.last_record, generation=client.last_generation, seed=seed,
                                source='trained_warm_start_model', attempt=attempt, evaluated=False)
                        resolution = dict(accepted=True, item=item)
                        items.append(item)
                    except (ValueError, TypeError, KeyError, IndexError, AssertionError) as exc:
                        resolution = dict(accepted=False, error=str(exc))
                    with db:
                        db.execute('UPDATE samples SET resolved=? WHERE attempt=?',
                                   (json.dumps(resolution, allow_nan=False), attempt))
                    atomic(out / f'worker_{args.worker:02}.json', dict(status='generating', task=task,
                        attempts=attempt + 1, accepted=len(items), pid=os.getpid(), at=time.time()))
                if len(items) < count:
                    fallback = out / (task + '.fallback.json')
                    saved = read(fallback) if fallback.exists() else dict(draws=0, items=[])
                    for item in saved['items']:
                        if args.domain == 'query':
                            _, key = validate('query', task, json.dumps({'plan':item['plan']}))
                        else:
                            space.check_configuration(Configuration(space, values=item['config']))
                            key = configuration_key(item['config'])
                        assert key not in seen
                        seen.add(key)
                        items.append(item)
                    if args.domain == 'query':
                        definition, codec, _, _ = query_data.definition(task)
                    while len(items) < count and saved['draws'] < 10000:
                        draw = saved['draws']
                        seed = int.from_bytes(__import__('hashlib').sha256(
                            f'{args.domain}:{args.cohort}:{task}:random:{draw}'.encode()).digest()[:7], 'big')
                        try:
                            if args.domain == 'query':
                                raw = query_proposal(definition, codec, random.Random(seed))['plan']
                                value, key = validate('query', task, json.dumps({'plan':raw}))
                            else:
                                space.seed(seed % (2 ** 32))
                                config = space.sample_configuration()
                                space.check_configuration(config)
                                value = dict(index=len(items) + 1, config=dict(config))
                                key = configuration_key(config)
                            if key in seen:
                                raise ValueError('duplicate')
                        except (ValueError, TypeError, KeyError, IndexError, AssertionError):
                            pass
                        else:
                            item = dict(value, source='random_valid_fallback', random_seed=seed,
                                random_draw=draw, evaluated=False)
                            seen.add(key)
                            items.append(item)
                            saved['items'].append(item)
                        saved['draws'] += 1
                        atomic(fallback, saved)
                if len(items) != count:
                    raise RuntimeError(f'{task}: only {len(items)}/{count} valid configurations')
                atomic(target, dict(task=task, domain=args.domain, cohort=args.cohort, items=items,
                    model=trained['model'], weights_sha256=trained['weights_sha256'],
                    model_attempt_limit=cap,
                    model_attempts=db.execute('SELECT count(*) FROM samples').fetchone()[0],
                    model_items=sum(item['source'] == 'trained_warm_start_model' for item in items),
                    random_items=sum(item['source'] == 'random_valid_fallback' for item in items),
                    evaluated=False, generation_policy='query_cap200_random_valid_fill' if args.domain == 'query'
                    else 'taskset_cap200_unique_random_valid_fill', at=time.time()))
                atomic(out / f'worker_{args.worker:02}.json', dict(status='task_complete', task=task,
                    accepted=len(items), pid=os.getpid(), at=time.time()))
            finally:
                db.close()


if __name__ == '__main__':
    main()
