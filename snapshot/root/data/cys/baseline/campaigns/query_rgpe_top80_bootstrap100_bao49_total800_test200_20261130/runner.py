#!/usr/bin/env python3
"""Durable Query LOLBO continuation from the frozen BOLT30 observations."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import types

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117')
TASKSET_LOLBO = Path('/root/data/cys/baseline/campaigns/taskset_bolt_semanticopt_test200_20261031/code/mindware/components/optimizers')
TOOLS = Path('/root/data/cys/llmoptimizer_benchmark/tools')
PYTHON = '/root/data/cys/envs/bolt_clean_venv/bin/python'
HOST = 'LLMOptimizer4'
WORKER_INDICES = tuple(range(24, 29))

sys.path.insert(0, str(SOURCE / 'batch_code'))
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TASKSET_LOLBO))

from query_protocol import atomic, digest
from query_data import canonicalize, definition, plan_key
from single_method import Journal, best, observed, seed_for
from query_vae_client import QueryVAEBackend
import lolbo_turbo_port as lolbo


def recipe():
    return json.loads((ROOT / 'recipe.json').read_text())


def worker_specs():
    dbroot = SOURCE / 'databases' / HOST
    scratchroot = SOURCE / 'scratch' / HOST
    return [dict(index=i, host=HOST, db_port=19720 + i - 22,
                 pgdata=str(dbroot / f'w{i}'),
                 scratch=str(scratchroot / f'worker{i}'),
                 postgres_cpus=list(range(68 + 4 * (i - 22), 71 + 4 * (i - 22))),
                 optimizer_cpu=71 + 4 * (i - 22)) for i in WORKER_INDICES]


def identity(task):
    cfg = recipe()
    return dict(recipe_sha256=digest(ROOT / 'recipe.json'), task=task,
                pool_sha256=cfg['pool_sha256'], vae_sha256=cfg['vae_sha256'],
                method='query_vae_lolbo_dkl_ts_native_codec', rounds=77, batch_size=10)


def validate_pins():
    for path, expected in recipe()['pinned_files'].items():
        if digest(path) != expected:
            raise ValueError('Pinned LOLBO input changed: ' + path)


def load_pool(task):
    cfg = recipe()
    path = Path(cfg['pool_path'])
    if digest(path) != cfg['pool_sha256']:
        raise ValueError('Frozen BOLT pool changed')
    data = json.loads(path.read_text())
    rows = data['tasks'][task]
    if len(rows) != cfg['warm_start_rows']:
        raise ValueError('Expected the exact configured measured initialization')
    for row in rows:
        canonicalize(task, row['plan'], strict=True)
    if best(rows) is None:
        raise ValueError('BOLT pool has no uncensored incumbent')
    return rows


def valid_fallback(task, rows):
    d, _, _, _ = definition(task)
    from workload.workloads import WorkloadSpec, OracleCodec
    from oracle.oracle import plan_has_crossjoin
    spec = WorkloadSpec.from_definition(d, OracleCodec.Aliases)
    valid = [r for r in rows if not r['censored'] and
             not plan_has_crossjoin(spec, list(r['plan']))]
    if not valid:
        raise ValueError('BOLT pool has no uncensored non-crossjoin VAE fallback')
    return min(valid, key=lambda r: r['runtime'])['plan']


def encode_rows(vae, rows):
    import numpy as np
    z = np.asarray(vae.encode([r['plan'] for r in rows]), dtype=np.float32)
    if z.shape != (len(rows), 64) or not np.isfinite(z).all():
        raise ValueError('VAE returned invalid posterior means')
    return z.tolist()


def fit_lolbo(model, mll, x, y, epochs):
    """Match the frozen LOLBO updater while reducing modern batched MLL output."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    model = model.train()
    optimizer = torch.optim.Adam([{'params': model.parameters(), 'lr': 0.01}], lr=0.01)
    batch_size = min(len(y), 128)
    loader = DataLoader(TensorDataset(x, y.squeeze(-1)), batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        for inputs, scores in loader:
            optimizer.zero_grad()
            loss = -mll(model(inputs), scores)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model.eval()


def make_initial(task, rows, vae):
    for row, z in zip(rows, encode_rows(vae, rows)):
        row['z'] = z
    return dict(rows=rows, rounds=[], turbo=vars(lolbo.TurboState(
        dim=64, batch_size=10, best_value=max(-r['runtime'] for r in rows if not r['censored']))))


def next_batch(task, state, vae, round_number):
    import numpy as np
    import torch

    rows = state['rows']
    observed_rows = []
    observed_keys = set()
    seen = {plan_key(r['plan']) for r in rows}
    for row in rows:
        key = plan_key(row['plan'])
        if not row['censored'] and key not in observed_keys:
            observed_rows.append(row)
            observed_keys.add(key)
    if not observed_rows:
        raise ValueError('LOLBO needs an uncensored incumbent')
    x = torch.tensor([r['z'] for r in observed_rows], dtype=torch.float32)
    y = torch.tensor([-r['runtime'] for r in observed_rows], dtype=torch.float32).view(-1, 1)
    turbo = lolbo.TurboState(**state['turbo'])
    device = torch.device('cpu')
    model, mll = lolbo.make_surrogate(x, device)
    seed = seed_for(task, 'lolbo', round_number, recipe()['seed'])
    torch.manual_seed(seed % (2**63 - 1))
    model = fit_lolbo(model, mll, x, y, 20 if round_number == 1 else 2)
    accepted, rejected = [], []
    for retry in range(recipe()['proposal_policy']['max_latent_batches']):
        torch.manual_seed((seed + retry) % (2**63 - 1))
        with torch.no_grad():
            z = lolbo.generate_batch(turbo, model, x, y, batch_size=10,
                                     n_candidates=2000, device=device, unit_cube=False)
        if z.shape != (10, 64) or not torch.isfinite(z).all():
            raise ValueError('LOLBO returned an invalid latent batch')
        decoded = vae.decode(z.tolist(), seed=(seed + retry) % (2**31 - 1))
        for latent, item in zip(z.tolist(), decoded):
            try:
                plan = canonicalize(task, item['plan'])
                plan = canonicalize(task, plan, strict=True)
                key = plan_key(plan)
                if item.get('fallback') or key in seen:
                    raise ValueError('decoder fallback or duplicate')
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                rejected.append(dict(retry=retry, error=str(exc), decoded=item))
                continue
            accepted.append(dict(plan=plan, proposed_z=latent, raw_vae_tokens=item['plan'], decode_retries=item.get('decode_retries'), native_canonicalized=item['plan'] != plan))
            seen.add(key)
            if len(accepted) == 10:
                return dict(items=accepted, rejected=rejected,
                            fit=dict(train_rows=len(observed_rows), epochs=20 if round_number == 1 else 2,
                                     seed=seed))
        atomic(ROOT / 'runs' / task / 'proposal_progress.json', dict(task=task, round=round_number, latent_batches=retry+1, latent_attempts=(retry+1)*10, accepted=len(accepted), rejected=len(rejected), last_rejections=rejected[-10:], at=time.time()))
    raise RuntimeError(f'Could only decode {len(accepted)}/10 unique feasible plans')


def oracle(task):
    from backends import oracle as make_oracle
    return make_oracle(task, recipe()['timeout_seconds'])


def run_task(task, max_rounds=None):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    validate_pins()
    pool = load_pool(task)
    fallback = valid_fallback(task, pool)
    vae = QueryVAEBackend(recipe()['vae_pool'], task, fallback, seed=recipe()['seed'])
    offset = int(os.environ.get('QUERY_LOLBO_VAE_OFFSET', '0')) % len(vae.pool.endpoints)
    vae.pool.endpoints = vae.pool.endpoints[offset:] + vae.pool.endpoints[:offset]
    extra_endpoints = [url for url in os.environ.get('QUERY_LOLBO_VAE_ENDPOINTS', '').split(',') if url]
    preferred_endpoints = list(dict.fromkeys(extra_endpoints))
    fallback_endpoints = [url for url in vae.pool.endpoints
                          if url not in preferred_endpoints]
    vae.pool.endpoints = preferred_endpoints + fallback_endpoints
    vae.pool.counter = 0
    from concurrent.futures import ThreadPoolExecutor
    def decode_parallel(self, vectors, seed=None):
        if seed is None:
            seed = self.seed + self.decode_index
            self.decode_index += 1
        endpoints = self.pool.endpoints
        offset = int(os.environ.get('QUERY_LOLBO_VAE_OFFSET', '0')) % len(endpoints)
        def one(pair):
            index, vector = pair
            endpoint = endpoints[(offset + index) % len(endpoints)]
            payload = json.dumps(dict(z=[vector], task=self.task, fallback=self.fallback,
                op='decode', seed=(seed+index) % (2**31-1)), allow_nan=False).encode()
            req = urllib.request.Request(endpoint+'/inference', data=payload,
                headers={'Content-Type':'application/json', 'Authorization':'Bearer '+self.pool.token})
            with urllib.request.urlopen(req, timeout=600) as response:
                result = json.load(response)
            if 'error' in result: raise RuntimeError(result['error'])
            return result['rows'][0]
        with ThreadPoolExecutor(max_workers=min(8,len(vectors))) as executor:
            return list(executor.map(one, enumerate(vectors)))
    vae.decode = types.MethodType(decode_parallel, vae)
    folder = ROOT / 'runs' / task
    folder.mkdir(parents=True, exist_ok=True)
    journal = Journal(folder / 'runtime.sqlite', identity(task))
    try:
        state = journal.get('lolbo_state')
        if state is None:
            state = make_initial(task, pool, vae)
            journal.put('lolbo_state', state)
        elif len(state['rows']) < recipe()['warm_start_rows']:
            raise ValueError('Persisted LOLBO state lost BOLT initial rows')
        evaluate = oracle(task)
        target = min(recipe()['rounds'], max_rounds) if max_rounds is not None else recipe()['rounds']
        while len(state['rounds']) < target:
            if (ROOT / 'PAUSE').exists():
                return
            number = len(state['rounds']) + 1
            count = min(recipe()['batch_size'], recipe()['total_observations'] - len(state['rows']))
            if count <= 0:
                raise ValueError('Budget exhausted before configured final round')
            batch = journal.once(f'proposal/{number}',
                dict(task=task, round=number, batch_size=count),
                lambda: next_batch(task, state, vae, number))
            if len(batch['items']) != count:
                raise ValueError('RGPE batch size differs from remaining budget')
            results = []
            for slot, item in enumerate(batch['items']):
                result = journal.once(f'measurement/{number}/{slot}',
                    dict(plan=item['plan']), lambda p=item['plan']: evaluate(p), measurement=True)
                row = observed(item['plan'], result, len(state['rows']) + len(results), 'lolbo')
                results.append(row)
                atomic(folder / 'progress.json', dict(task=task, completed_rounds=number - 1,
                    active_round=number, round_offset=len(results), rows=len(state['rows']) + len(results),
                    attempts=len(state['rows']) - recipe()['warm_start_rows'] + len(results), best_runtime=best(state['rows'] + results),
                    at=time.time()))
            encoded = encode_rows(vae, results)
            for row, z in zip(results, encoded):
                row['z'] = z
            turbo = lolbo.TurboState(**state['turbo'])
            scores = [-r['runtime'] for r in results if not r['censored']]
            if not scores:
                scores = [turbo.best_value]
            turbo = lolbo.update_state(turbo, torch.tensor(scores, dtype=torch.float32).view(-1, 1))
            if turbo.restart_triggered:
                turbo = lolbo.TurboState(dim=64, batch_size=10,
                    best_value=max(-r['runtime'] for r in state['rows'] + results if not r['censored']))
            state['rows'].extend(results)
            state['rounds'].append(dict(round=number, fit=batch['fit'], rejected=batch['rejected'],
                results=[dict(plan=r['plan'],runtime=r['runtime'],censored=r['censored']) for r in results],
                best_runtime=best(state['rows'])))
            state['turbo'] = vars(turbo)
            journal.put('lolbo_state', state)
            atomic(folder / 'progress.json', dict(task=task, completed_rounds=number,
                rows=len(state['rows']), attempts=len(state['rows']) - recipe()['warm_start_rows'], best_runtime=best(state['rows']), at=time.time()))
        if max_rounds is None:
            if len(state['rows']) != recipe()['total_observations']:
                raise ValueError('Final observation count differs from exact budget')
            atomic(folder / 'complete.json', dict(identity=identity(task), attempts=len(state['rows']) - recipe()['warm_start_rows'],
                rows=state['rows'], rounds=state['rounds'], best_runtime=best(state['rows']),
                status='complete', at=time.time()))
    finally:
        journal.close()
