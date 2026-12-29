#!/usr/bin/env python3
"""Evaluate the next TaskSet cohort with the trained BOLT starts and LOLBO loop."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = Path('/root/data/cys/baseline/campaigns/taskset_bolt_semanticopt_test200_20261031')
METHODS = HERE / 'methods'
sys.path.insert(0, str(METHODS / 'fsbo' / 'code'))
sys.path.insert(0, str(OLD / 'code'))

from campaign_io import TaskStore
from run_taskset_semanticopt import settle_task
from bolt_taskset_optimizer import BOLTTaskSetOptimizer
from bolt_result_recovery import recover_result, prepare_result

TASKS = json.loads((HERE / 'tasks.json').read_text())
PROTOCOL = dict(training_steps=1000, eval_every_n=1000, num_replicas=1)
METRIC = 'min_normalized_valid_outer'


class NoInference:
    """BOLT's post-start LOLBO loop does not call the language model."""
    calls = 0

    def inference_state(self):
        return None

    def restore_inference_state(self, _state):
        return None


def task_path(task, trials=100):
    folder = 'bolt' if trials == 100 else 'preflight'
    return HERE / 'results' / folder / (task + '.sqlite')


def run_task(task, cpu, trials):
    start_path = HERE / 'warmstarts' / (task + '.json')
    starts = json.loads(start_path.read_text())
    if len(starts) != 10:
        raise ValueError(f'{task}: expected 10 warm starts')
    run_path = task_path(task, trials)
    identity = dict(campaign='taskset_bolt_fsbo_rgpe_next50_20261224', task_id=task,
                    method='bolt_model_warmstarts', seed=1, budget=trials,
                    warmstarts_sha256=__import__('hashlib').sha256(start_path.read_bytes()).hexdigest(),
                    protocol=PROTOCOL, objective_metric=METRIC)
    store = TaskStore(run_path, identity)
    try:
        if store.get('completion'):
            return 'complete'
        if store.get('paused'):
            return 'paused'
        runtime = HERE / 'runtimes' / f'bolt_{task}'
        if not runtime.exists():
            shutil.copytree(METHODS / 'fsbo' / 'runtime_template', runtime, symlinks=True)
        os.environ.update(TASKSET_RUNTIME_ROOT=str(runtime),
            TASKSET_EVAL_DIR=str(METHODS / 'fsbo' / 'eval_wrapper'),
            TASKSET_ROOT=str(METHODS / 'fsbo' / 'taskset_data'),
            TASKSET_BASELINE_CACHE=str(METHODS / 'fsbo' / 'task_baselines.json'),
            TASKSET_EVAL_PYTHON='/root/data/cys/conda_envs/taskset_eval/bin/python',
            TASKSET_EVAL_THREADS='1', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
            PYTHONPATH=str(METHODS / 'fsbo' / 'code'))
        os.sched_setaffinity(0, {cpu})
        import importlib.util
        adapter_module_name = 'mindware.domains.dlhpo.taskset_adapter'
        if adapter_module_name not in sys.modules:
            adapter_file = METHODS / 'fsbo' / 'code/mindware/domains/dlhpo/taskset_adapter.py'
            spec = importlib.util.spec_from_file_location(adapter_module_name, adapter_file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[adapter_module_name] = module
            spec.loader.exec_module(module)
        TaskSetAdapter = sys.modules[adapter_module_name].TaskSetAdapter
        adapter = TaskSetAdapter(task={'task_id': task}, dummy=False,
            oracle_work_dir=HERE / 'results' / 'bolt' / (task + '_oracle'),
            baseline_cache=METHODS / 'fsbo' / 'task_baselines.json',
            objective_metric=METRIC, warm_timeout=3600, replica_timeout=2400, **PROTOCOL)
        space = adapter.search_space()
        optimizer = BOLTTaskSetOptimizer(space, starts, lambda _decision: None, seed=1)
        client = NoInference()
        def evaluate(config, _checkpoint):
            recovered = recover_result(adapter, config, _checkpoint)
            if recovered is not None:
                _checkpoint.put('evaluation_result', recovered)
                print(json.dumps(dict(task=task, status='recovered_measured_result',
                                      source=recovered['recovery']['source'])), flush=True)
                return recovered
            _checkpoint.put('evaluation_started', dict(started_at=time.time(), pid=os.getpid(),
                                                       config=config))
            result = adapter.evaluate_config(config)
            ok = bool(result.feasible and __import__('math').isfinite(result.objective))
            measured = prepare_result(dict(status='success' if ok else 'failure',
                                           objective=float(result.objective), info=result.info))
            _checkpoint.put('evaluation_result', measured)
            return measured
        settle_task(store, optimizer, client, NoInference(), evaluate, trials)
        return 'complete'
    finally:
        store.close()


def worker(index, cpus, trials):
    failed_tasks = set()
    while True:
        made_progress = False
        pending = False
        for task in TASKS:
            if task in failed_tasks:
                continue
            store_path = task_path(task, trials)
            if store_path.exists():
                try:
                    import sqlite3
                    with sqlite3.connect(f'file:{store_path}?mode=ro', uri=True, timeout=1) as db:
                        state = {k: json.loads(v) for k, v in db.execute(
                            "SELECT key,value FROM state WHERE key IN ('completion','paused')")}
                    if state.get('completion') or state.get('paused'):
                        continue
                except Exception:
                    pass
            pending = True
            try:
                state = run_task(task, cpus[index], trials)
                made_progress |= state == 'complete'
                if state == 'complete':
                    print(json.dumps(dict(worker=index, task=task, status=state)), flush=True)
            except BlockingIOError:
                continue
            except Exception:
                import traceback
                traceback.print_exc()
                failed_tasks.add(task)
                print(json.dumps(dict(worker=index, task=task, status='needs_review')), flush=True)
        if not pending:
            return
        if not made_progress:
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--worker-index', type=int)
    parser.add_argument('--task-id')
    args = parser.parse_args()
    allowed = sorted(os.sched_getaffinity(0))
    if args.workers > len(allowed):
        raise ValueError(f'{args.workers} workers exceed {len(allowed)} available CPUs')
    if args.task_id:
        if args.task_id not in TASKS:
            raise ValueError('Task is outside the pinned evaluation cohort')
        print(json.dumps(dict(task=args.task_id,
            status=run_task(args.task_id, allowed[0], args.trials))), flush=True)
        return
    if args.worker_index is not None:
        worker(args.worker_index, allowed[:args.workers], args.trials)
    else:
        procs = []
        for i in range(args.workers):
            log = (HERE / 'logs' / f'bolt_worker_{i:02d}.log').open('a')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
            procs.append(subprocess.Popen([sys.executable, __file__, '--workers', str(args.workers),
                                           '--trials', str(args.trials), '--worker-index', str(i)],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                start_new_session=True))
            time.sleep(0.1)
        (HERE / 'bolt_launcher.json').write_text(json.dumps(dict(pids=[p.pid for p in procs],
            workers=len(procs), trials=args.trials, launched_at=time.time()), indent=2) + '\n')
        print(json.dumps(dict(launched=len(procs), pids=[p.pid for p in procs])))


if __name__ == '__main__':
    main()
