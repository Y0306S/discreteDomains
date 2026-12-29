#!/usr/bin/env python3
"""Finite, resumable stages invoked by the overnight controller."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time

from common import *


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def select_labels(rows, domain):
    if domain == 'query':
        candidates = [(float(row['runtime']), row['observation_index'], row['plan'], row)
            for row in rows if row.get('first_occurrence') and row.get('feasible')
            and not row.get('censored') and finite(row.get('runtime'))]
    else:
        candidates = [(float(row['evaluation']['objective']), row['attempt'], row['config'], row)
            for row in rows if row['status'] == 'success' and finite(row['evaluation'].get('objective'))]
    candidates.sort(key=lambda row: (row[0], row[1]))
    chosen, seen = [], set()
    for row in candidates:
        key = json.dumps(row[2], sort_keys=True, separators=(',', ':'), allow_nan=False)
        if key in seen:
            continue
        chosen.append(row)
        seen.add(key)
        if len(chosen) == 10:
            return chosen
    raise ValueError(f'Need ten distinct finite measured {domain} labels; found {len(chosen)}')


def build_training(domain, completed):
    assert completed in (2, 3)
    target = stage_root(domain, completed)
    output = target / 'data'
    output.mkdir(parents=True, exist_ok=True)
    original = ROOT / ('round1/query' if domain == 'query' else 'round2/taskset')
    examples = jsonl(original / 'train.jsonl')
    provenance = jsonl(original / 'provenance.jsonl')
    assert len(examples) == len(provenance) == 500
    assert {row['task_id'] for row in provenance} == set(cohort_tasks(domain, 1))
    if domain == 'query':
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, '/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
        from online_prompts import query_messages
        from query_data import task_description
        make_messages = lambda task, config: query_messages(task, task_description(task), config)
    else:
        sys.path.insert(0, str(OLD / 'code'))
        from bolt_prompt import build_messages
        from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
        profiles = read(OLD / 'assets/task_specs.json')
        space = cs_from_spec(read(OLD / 'assets/schema.json'))
        make_messages = lambda task, config: build_messages(task,
            {'task_family': profiles[task]['task_family'], 'spec': profiles[task]['task_spec']}, space, config)
    for cohort in range(2, completed + 1):
        progress = evaluation_progress(domain, cohort, verify=True)
        if progress['complete_tasks'] != 50:
            raise ValueError(f'{domain} cohort{cohort} is incomplete; training held')
        root = evaluation(domain, cohort)
        for task in cohort_tasks(domain, cohort):
            if domain == 'query':
                source = root / 'runs' / task / 'complete.json'
                rows = read(source)['rows']
            else:
                source = root / 'results/bolt' / (task + '.sqlite')
                with sqlite3.connect(f'file:{source}?mode=ro', uri=True) as db:
                    rows = [json.loads(row[0]) for row in db.execute('SELECT payload FROM rounds ORDER BY attempt')]
            source_digest = sha(source)
            for rank, (objective, index, config, row) in enumerate(select_labels(rows, domain), 1):
                examples.append(dict(messages=make_messages(task, config)))
                provenance.append(dict(example_index=len(examples) - 1, task_id=task, rank=rank,
                    objective_minimize=objective, observation_index=index, source_path=str(source),
                    source_sha256=source_digest, source_cohort=cohort, source_method='online_bolt',
                    labels_censored=False, labels_feasible=True))
    trained_tasks = tasks(domain)[:completed * 50]
    held_out = cohort_tasks(domain, completed + 1)
    assert set(trained_tasks).isdisjoint(held_out)
    assert len(examples) == 500 * completed
    assert set(row['task_id'] for row in provenance) == set(trained_tasks)
    for name, data in [('train.jsonl', examples), ('provenance.jsonl', provenance)]:
        content = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n' for row in data)
        path = output / name
        if path.exists() and path.read_text() != content:
            raise ValueError('Refusing to change prepared training labels: ' + str(path))
        path.write_text(content)
    atomic(output / 'dataset_info.json', read(original / 'dataset_info.json'))
    manifest = dict(domain=domain, completed_cohorts=completed, training_tasks=trained_tasks,
        evaluation_tasks=held_out, examples=len(examples), top_distinct_labels_per_task=10,
        model_initialization=BASE, epochs=5, train_sha256=sha(output / 'train.jsonl'),
        provenance_sha256=sha(output / 'provenance.jsonl'), data_leakage_check='passed')
    atomic(output / 'manifest.json', manifest)
    import yaml
    cfg = yaml.safe_load((ROOT / 'round1/training/query.yaml').read_text())
    cfg.update(dataset_dir=str(output), dataset=next(iter(read(output / 'dataset_info.json'))),
        output_dir=str(target / 'model'), model_name_or_path=BASE, resume_from_checkpoint=None,
        save_total_limit=1)
    (target / 'training.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    atomic(target / 'prepared.json', dict(**manifest, config_sha256=sha(target / 'training.yaml')))
    return manifest


def verify_training(domain, completed):
    root = stage_root(domain, completed)
    model = root / 'model'
    state = read(model / 'trainer_state.json')
    assert abs(state['epoch'] - 5.0) < 0.001
    assert state['global_step'] == state['max_steps'] > 0
    for row in state.get('log_history', []):
        for key in ['loss', 'train_loss', 'learning_rate', 'grad_norm']:
            if key in row and not finite(row[key]):
                raise ValueError('Nonfinite training metric: ' + key)
    weights = model / 'model.safetensors'
    assert weights.is_file() and weights.stat().st_size > 10_000_000_000
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    scanned = 0
    with safe_open(str(weights), framework='pt', device='cpu') as stream:
        for key in stream.keys():
            tensor = stream.get_tensor(key).reshape(-1)
            for chunk in tensor.split(8_000_000):
                if not bool(torch.isfinite(chunk).all()):
                    raise ValueError('Nonfinite model tensor: ' + key)
            scanned += 1
    assert (model / 'tokenizer.json').is_file()
    receipt = dict(status='complete', domain=domain, training_tasks=completed * 50,
        epoch=state['epoch'], global_step=state['global_step'], tensors_verified=scanned,
        weights_sha256=sha(weights), model=str(model), base_model=BASE,
        prepared_sha256=sha(root / 'prepared.json'), at=time.time())
    atomic(root / 'TRAINED.json', receipt)
    return receipt


def prepare_query(cohort):
    out = evaluation('query', cohort)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'PREPARED.json').exists():
        return read(out / 'PREPARED.json')
    gen = generation('query', cohort)
    assert read(gen / 'COMPLETE.json')['tasks'] == 50
    recipe = read(QUERY_TEMPLATE / 'recipe.json')
    pool = read(recipe['pool_path'])
    additional = dict(generation_only=True, evaluated=False, sql_evaluations=0,
        original_warm30_pool_sha256=recipe['pool_sha256'], tasks={})
    for task in cohort_tasks('query', cohort):
        items = read(gen / (task + '.json'))['items']
        assert len(items) == 20
        additional['tasks'][task] = [dict(item, evaluated=False, validated=True, cross_join=False) for item in items]
        assert len(pool['tasks'][task]) == 30
    atomic(out / 'additional20_pool.json', additional)
    for folder in ['claims', 'dispatch', 'infrastructure', 'locks', 'logs', 'operations',
                   'processes', 'publication', 'runs', 'services', 'worker_pauses']:
        (out / folder).mkdir(exist_ok=True)
    shutil.copytree(QUERY_TEMPLATE / 'code', out / 'code', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['runtime.py', 'random_feasible_fallback_20261129.json']:
        shutil.copy2(QUERY_TEMPLATE / name, out / name)
    fallback = read(out / 'random_feasible_fallback_20261129.json')
    fallback['tasks'] = {task:dict(failed_round=0, failed_proposal=None)
                         for task in cohort_tasks('query', cohort)}
    atomic(out / 'random_feasible_fallback_20261129.json', fallback)
    allocation_override = OPS / 'query_allocation_override.json'
    allocation = read(allocation_override if allocation_override.exists()
                      else QUERY_TEMPLATE / 'allocation.json')
    # Local TaskSet owns CPUs 0–49. Reuse seven existing local PG lanes on
    # CPUs 50–77, leaving two of the 80 quota cores for support work.
    local_slots = allocation['hosts']['Controller']['slots'][:7]
    for index, slot in enumerate(local_slots):
        cpus = list(range(50 + index * 4, 54 + index * 4))
        slot.update(cpus=cpus, optimizer_cpu=cpus[-1], postgres_cpus=cpus[:-1])
    allocation['hosts']['Controller']['slots'] = local_slots
    if not allocation_override.exists():
        allocation['note'] = 'Automatic joint cycle: TaskSet CPUs0-49, query CPUs50-77; remote lanes unchanged; two local cores reserved.'
    atomic(out / 'allocation.json', allocation)
    for path in (QUERY_TEMPLATE / 'infrastructure').glob('*.json'):
        shutil.copy2(path, out / 'infrastructure' / path.name)
    shutil.copy2(QUERY_TEMPLATE / 'services/vae_pool.json', out / 'services/vae_pool.json')
    recipe.update(name=f'bolt_online_query_cohort{cohort}_total800_20261224',
        tasks=cohort_tasks('query', cohort), cohort=cohort,
        worker_capacity=sum(len(host['slots']) for host in allocation['hosts'].values()),
        additional_pool_path=str(out / 'additional20_pool.json'),
        additional_pool_sha256=sha(out / 'additional20_pool.json'),
        vae_pool=str(out / 'services/vae_pool.json'),
        model_generation_provenance=read(gen / 'COMPLETE.json'),
        authorization='Automatic overnight training/generation/CPU evaluation authorized 2026-12-24')
    pins = {}
    for filename in read(QUERY_TEMPLATE / 'recipe.json')['pinned_files']:
        old = Path(filename)
        path = out / old.relative_to(QUERY_TEMPLATE) if old.is_relative_to(QUERY_TEMPLATE) else old
        if old.name == 'query_additional20_pool.json':
            continue
        pins[str(path)] = sha(path)
    pins[str(out / 'additional20_pool.json')] = sha(out / 'additional20_pool.json')
    recipe['pinned_files'] = pins
    atomic(out / 'recipe.json', recipe)
    atomic(out / 'operational_pins.json', {str(out / name):sha(out / name)
        for name in ['runtime.py', 'allocation.json']})
    atomic(out / 'PREPARED.json', dict(cohort=cohort, domain='query', tasks=recipe['tasks'],
        recipe_sha256=sha(out / 'recipe.json'), author_vae_sha256=recipe['vae_sha256'],
        generation_sha256=sha(gen / 'COMPLETE.json'), at=time.time()))
    return read(out / 'PREPARED.json')


def prepare_taskset(cohort):
    out = evaluation('taskset', cohort)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'PREPARED.json').exists():
        return read(out / 'PREPARED.json')
    gen = generation('taskset', cohort)
    assert read(gen / 'COMPLETE.json')['tasks'] == 50
    for folder in ['logs', 'runtimes', 'results/bolt', 'warmstarts']:
        (out / folder).mkdir(parents=True, exist_ok=True)
    if not (out / 'methods').exists():
        (out / 'methods').symlink_to(TASKSET_TEMPLATE / 'methods', target_is_directory=True)
    atomic(out / 'tasks.json', cohort_tasks('taskset', cohort))
    for task in cohort_tasks('taskset', cohort):
        rows = read(gen / (task + '.json'))['items']
        assert len(rows) == 10
        atomic(out / 'warmstarts' / (task + '.json'), rows)
    for name in ['run_bolt_taskset_evaluation.py', 'bolt_result_recovery.py', 'supervise_bolt_workers.py']:
        shutil.copy2(TASKSET_TEMPLATE / name, out / name)
    atomic(out / 'PREPARED.json', dict(domain='taskset', cohort=cohort,
        tasks=cohort_tasks('taskset', cohort), trials=100, warmstarts=10,
        generation_sha256=sha(gen / 'COMPLETE.json'), at=time.time()))
    return read(out / 'PREPARED.json')


def publish_backup(domain, cohort, kind):
    """Publish measured histories/data; weights stay on persistent shared storage."""
    dest = OPS / 'backups' / f'{domain}-{cohort}-{kind}'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'hf_publication.json').exists():
        return read(dest / 'hf_publication.json')
    upload = dest / 'upload'
    upload.mkdir(exist_ok=True)
    archive = upload / 'artifacts.tar.gz'
    if kind == 'evaluation':
        assert evaluation_progress(domain, cohort, verify=True)['complete_tasks'] == 50
        root = evaluation(domain, cohort)
        if domain == 'query':
            paths = [root / 'recipe.json'] + [root / 'runs' / task / 'complete.json'
                for task in cohort_tasks(domain, cohort)]
            paths += [root / 'runs' / task / 'runtime.sqlite' for task in cohort_tasks(domain, cohort)]
        else:
            paths = [root / 'tasks.json'] + list((root / 'results/bolt').glob('*.sqlite'))
            paths += [f for f in (root / 'results/bolt').rglob('result') if f.is_file()]
            paths += [f for f in (root / 'results/bolt').rglob('custom_*.json') if f.is_file()]
    else:
        root = stage_root(domain, cohort if kind == 'training' else cohort - 1)
        if kind == 'training':
            assert read(root / 'TRAINED.json')['status'] == 'complete'
            paths = list((root / 'data').glob('*')) + [root / 'TRAINED.json', root / 'training.yaml']
        else:
            gen = root / 'generation'
            assert read(gen / 'COMPLETE.json')['tasks'] == 50
            paths = [f for f in gen.iterdir() if f.suffix in ('.json', '.sqlite')]
    manifest = []
    if not archive.exists():
        temp = archive.with_suffix('.tmp')
        with tarfile.open(temp, 'w:gz', compresslevel=2) as tar:
            for path in paths:
                assert path.is_file(), path
                name = str(path.relative_to(root))
                if path.suffix == '.sqlite':
                    snapshot = dest / 'sqlite_snapshots' / name
                    snapshot.parent.mkdir(parents=True, exist_ok=True)
                    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as source, sqlite3.connect(snapshot) as db:
                        source.backup(db)
                        assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
                    item = snapshot
                else:
                    item = path
                manifest.append(dict(path=name, sha256=sha(item), bytes=item.stat().st_size))
                tar.add(item, arcname='artifacts/' + name, recursive=False)
        atomic(upload / 'manifest.json', dict(files=manifest, model_weights_included=False))
        os.replace(temp, archive)
    atomic(upload / 'summary.json', dict(domain=domain, cohort=cohort, kind=kind,
        tasks=cohort_tasks(domain, cohort), completed_at=time.time(), model_weights_included=False))
    sys.path.insert(0, str(QUERY_TEMPLATE))
    from finish_and_publish import publish
    receipt = publish(upload, f'bolt-online-automatic-{domain}-cohort{cohort}-{kind}-20261224')
    atomic(dest / 'hf_publication.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['build', 'verify-training', 'prepare-evaluation', 'backup'])
    parser.add_argument('--domain', choices=['query', 'taskset'], required=True)
    parser.add_argument('--cohort', type=int, required=True)
    parser.add_argument('--kind', choices=['evaluation', 'training', 'generation'])
    args = parser.parse_args()
    if args.mode == 'build':
        result = build_training(args.domain, args.cohort)
    elif args.mode == 'verify-training':
        result = verify_training(args.domain, args.cohort)
    elif args.mode == 'prepare-evaluation':
        result = (prepare_query if args.domain == 'query' else prepare_taskset)(args.cohort)
    else:
        result = publish_backup(args.domain, args.cohort, args.kind)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
