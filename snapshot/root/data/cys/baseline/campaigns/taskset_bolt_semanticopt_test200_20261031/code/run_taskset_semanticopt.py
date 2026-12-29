#!/usr/bin/env python3
"""Prepared SemanticOpt TaskSet workers; no real work without --execute and validated gates."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from campaign_io import (InfrastructureError, TaskStore, canonical, process_group_cleanup,
                         require_live_gates, verify_campaign)

ROOT = Path(__file__).resolve().parents[1]


def context_for(root, task, space, settings):
    from mindware.components.optimizers.transfer_hpo.schema import configspace_spec, schema_spec
    spec = configspace_spec(space)
    profiles = json.loads((root / 'assets/task_specs.json').read_text())
    return dict(task_profile=profiles[task],
        objective=dict(name=settings['objective_metric'], direction='minimize', bounds=[0, 1],
            meaning='0 reaches the fixed reference; 1 gives no improvement over initialization'),
        protocol=dict(training_steps=settings['training_steps'], eval_every_n=settings['eval_every_n'],
                      num_replicas=settings['num_replicas'], validation_measurement_steps=[0, 1000]),
        total_evaluations_including_initial_observations=settings['evaluation_attempts'],
        ConfigSpace=dict(hyperparameters=schema_spec(space), conditions=spec['conditions'],
                         forbiddens=spec['forbiddens']),
        parameter_notes=[
            "Choose optimizer_family and only that family's active parameters; use exact JSON names and types.",
            '_inv stores 1 minus the decoded parameter; output the encoded key.',
            '_is_zero and _is_one override the decoded numeric value; the paired bounded numeric field remains required.',
            'Nesterov is disabled in this historical evaluator; nadamw_grid:use_nesterov must be false.',
            'NAdamW schedule fractions use a 10000-step horizon; evaluation still stops at 1000 steps.'])


def settle_task(store, optimizer, client, extractor, evaluator, budget, stop_after=None):
    saved = store.get('snapshot')
    if saved:
        optimizer.restore(saved['optimizer'])
        client.restore_inference_state(saved['inference'])
        extractor.calls = saved['extractor_calls']
    settled = 0
    while optimizer.trial_cnt < budget:
        pending = store.get('pending')
        if pending is None:
            store.put('snapshot', dict(optimizer=optimizer.state(), inference=client.inference_state(),
                                       extractor_calls=extractor.calls))
            optimizer._decisions = []
            proposal = optimizer._suggest()
            pending = dict(proposal=proposal, decisions=copy.deepcopy(optimizer._decisions),
                optimizer=optimizer.state(), inference=client.inference_state(), extractor_calls=extractor.calls)
            store.put('pending', pending)
        else:
            optimizer.restore(pending['optimizer'])
            client.restore_inference_state(pending['inference'])
            extractor.calls = pending['extractor_calls']
        result = store.get('evaluation_result')
        if result is None:
            if store.get('evaluation_started') is not None:
                raise InfrastructureError('An evaluation started but its outcome is unknown; inspect it before resuming')
            result = evaluator(pending['proposal']['config'], store)
        if result['status'] == 'infrastructure_error':
            raise InfrastructureError(canonical(result))
        if result['status'] not in ('success', 'failure', 'timeout'):
            raise InfrastructureError('Unknown evaluator status')
        optimizer.observe(pending['proposal'], result)
        rows = store.rows()
        previous_best = min((row['evaluation']['objective'] for row in rows
                             if row['evaluation']['status'] == 'success'), default=None)
        best = min(previous_best, result['objective']) if previous_best is not None and result['status'] == 'success' \
            else result.get('objective', previous_best)
        row = dict(attempt=optimizer.trial_cnt, config=pending['proposal']['config'],
            proposal=pending['proposal'], decisions=pending['decisions'], evaluation=result,
            status=result['status'], timeout=result['status'] == 'timeout',
            perf=result.get('perf'), best_objective=best, best_perf=-best if best is not None else None)
        snapshot = dict(optimizer=optimizer.state(), inference=client.inference_state(),
                        extractor_calls=extractor.calls)
        store.finish(optimizer.trial_cnt, row, snapshot)
        settled += 1
        if stop_after is not None and settled >= stop_after and optimizer.trial_cnt < budget:
            return
    store.put('completion', dict(attempts=budget, successful=sum(
        row['status'] == 'success' for row in store.rows()), status='complete'))


def run_bounded(command, request, timeout, store):
    started = time.monotonic()
    store.put('evaluation_started', dict(attempt=len(store.rows()) + 1, started_at=time.time(),
        host=os.environ.get('SEMANTICOPT_HOST'), phase='starting'))
    with tempfile.TemporaryFile(mode='w+') as log:
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log,
                text=True, start_new_session=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        except OSError as exc:
            result = dict(status='infrastructure_error', error=str(exc), elapsed_seconds=0)
            store.put('evaluation_result', result)
            return result
        try:
            try:
                process.communicate(canonical(request), timeout=max(0.01, timeout - (time.monotonic() - started)))
                result = store.get('evaluation_result')
                if result is None:
                    result = dict(status='infrastructure_error', error='Evaluator exited without a measured result',
                                  returncode=process.returncode)
            except subprocess.TimeoutExpired:
                process_group_cleanup(process.pid)
                process.wait(timeout=10)
                result = dict(status='timeout', error='whole evaluation exceeded deadline', timeout_seconds=timeout)
            result['elapsed_seconds'] = time.monotonic() - started
            log.flush()
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 65536))
            tail = log.read()
            if tail:
                result['supervisor_log_tail'] = tail
            store.put('evaluation_result', result)
            return result
        finally:
            process_group_cleanup(process.pid)
            process.wait(timeout=10)
            active = store.get('active_scratch')
            if active:
                active_path = Path(active).resolve()
                scratch_root = Path(request['scratch_root']).resolve()
                if active_path.parent != scratch_root or not active_path.name.startswith('taskset-semanticopt-'):
                    raise InfrastructureError('Refusing to clean an unrelated scratch directory')
                if active_path.exists():
                    shutil.rmtree(active_path)
                store.put('active_scratch', None)


def run_real_task(root, task, worker, settings, signature):
    from hf_qwen_client import HuggingFaceQwenClient
    from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
    from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
    from semanticopt_taskset_optimizer import SemanticOptOptimizer
    from qwen_inference_transport import SharedInferenceError
    import torch

    path = root / 'results' / (task + '.sqlite')
    store = TaskStore(path, dict(campaign=signature, task_id=task))
    try:
        if store.get('completion') or store.get('paused'):
            return
        os.environ['ML_QWEN_REQUEST_NAMESPACE'] = str(path)
        torch.manual_seed(int(hashlib.sha256(task.encode()).hexdigest()[:8], 16))
        space = cs_from_spec(json.loads((root / 'assets/schema.json').read_text()))
        client = HuggingFaceQwenClient(model_path=settings['model_identity']['base'],
            adapter_path=settings['model_identity']['adapter'], temperature=settings['temperature'],
            max_new_tokens=settings['max_new_tokens'], enable_thinking=False)
        extractor = GPTConfigurationExtractor(max_tokens=settings['extractor']['max_tokens'],
            timeout=settings['extractor']['timeout'], max_calls=settings['extractor']['max_calls_per_task'])
        resolver = StrictRecommendationResolver(space, extractor, default_on_error=True)

        def record(decision):
            optimizer._decisions.append(copy.deepcopy(decision))
            store.put('draft', optimizer._decisions)

        optimizer = SemanticOptOptimizer(space, client, resolver, context_for(root, task, space, settings), record)
        optimizer._decisions = []

        def evaluator(config, checkpoint):
            request = dict(campaign=str(root), database=str(path), task_id=task, configuration=config,
                           threads=len(worker['cpus']), scratch_root=settings['scratch_root'])
            return run_bounded([settings['worker_python'], '-B', str(root / 'code/evaluate_taskset.py')],
                               request, settings['evaluation_timeout_seconds'], checkpoint)
        try:
            settle_task(store, optimizer, client, extractor, evaluator, settings['evaluation_attempts'])
            store.put('paused', None)
        except (InfrastructureError, SharedInferenceError) as exc:
            store.put('paused', dict(error=str(exc), at=time.time(), worker=worker['name']))
    finally:
        store.close()


def task_status(root, task):
    path = root / 'results' / (task + '.sqlite')
    if not path.exists():
        return 'pending'
    try:
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=120) as db:
            values = {k: json.loads(v) for k, v in db.execute(
                "SELECT key,value FROM state WHERE key IN ('completion','paused')")}
            return 'complete' if values.get('completion') else 'paused' if values.get('paused') else 'pending'
    except sqlite3.OperationalError:
        return 'pending'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    settings = json.loads((ROOT / 'settings.json').read_text())
    workers = json.loads((ROOT / 'workers.json').read_text())
    worker = next(row for row in workers if row['name'] == args.worker)
    tasks = json.loads((ROOT / 'assets/tasks.json').read_text())
    eligible = [t for t in tasks if worker['level'] == 'heavy' or t['level'] == 'light']
    if worker['level'] == 'heavy':
        eligible.sort(key=lambda row: (row['level'] != 'heavy', -row['historical_mean_seconds']))
    signature = verify_campaign(ROOT)
    if not args.execute:
        print(json.dumps(dict(prepared=True, launched=False, worker=worker,
            eligible_tasks=len(eligible), evaluation_attempts=settings['evaluation_attempts'],
            timeout_seconds=settings['evaluation_timeout_seconds'])))
        return
    require_live_gates(ROOT)
    if not os.environ.get('ML_QWEN_POOL_CONFIG'):
        raise InfrastructureError('Shared inference is required; a worker must never load a local GPU model')
    os.sched_setaffinity(0, worker['cpus'])
    os.environ.pop('ML_SESSION_DIR', None)
    os.environ.update(SEMANTICOPT_HOST=worker['host'], ML_RUN_ID=settings['run_id'],
        OMP_NUM_THREADS=str(len(worker['cpus'])), OPENBLAS_NUM_THREADS=str(len(worker['cpus'])),
        MKL_NUM_THREADS=str(len(worker['cpus'])), CUDA_VISIBLE_DEVICES='')
    while True:
        outstanding = False
        for task in eligible:
            status = task_status(ROOT, task['task_id'])
            if status in ('complete', 'paused'):
                continue
            outstanding = True
            try:
                run_real_task(ROOT, task['task_id'], worker, settings, signature)
            except BlockingIOError:
                continue
        if not outstanding:
            break
        time.sleep(10)


if __name__ == '__main__':
    main()
