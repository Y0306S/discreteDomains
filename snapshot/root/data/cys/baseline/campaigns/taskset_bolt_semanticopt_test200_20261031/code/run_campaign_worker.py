"""Independent BOLT/SemanticOPT task workers with opportunistic CPU admission."""
import argparse
import copy
import json
import os
from pathlib import Path
import sqlite3
import time
import traceback

from campaign_io import InfrastructureError, TaskStore, require_live_gates, verify_campaign
from cpu_admission import evaluation_slot
from run_taskset_semanticopt import context_for, run_bounded, settle_task

ROOT = Path(__file__).resolve().parents[1]


def status(path):
    if not path.exists():
        return 'pending'
    try:
        with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=120) as db:
            data = {k: json.loads(v) for k,v in db.execute("SELECT key,value FROM state WHERE key IN ('completion','paused')")}
    except sqlite3.OperationalError:
        # A peer may have created the SQLite inode but not yet committed its tables.
        return 'pending'
    return 'complete' if data.get('completion') else 'paused' if data.get('paused') else 'pending'


def run_task(task, method, worker, settings, signature):
    import torch
    from hf_qwen_client import HuggingFaceQwenClient
    from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
    from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
    from semanticopt_taskset_optimizer import SemanticOptOptimizer
    from bolt_taskset_optimizer import BOLTTaskSetOptimizer
    from qwen_inference_transport import SharedInferenceError

    starts = None
    if method == 'bolt':
        start_path = ROOT / 'starts' / (task + '.sqlite')
        if not start_path.exists() or status(start_path) != 'complete':
            return False
        with sqlite3.connect(f'file:{start_path}?mode=ro', uri=True) as db:
            starts = [json.loads(row[0]) for row in db.execute('SELECT payload FROM rounds ORDER BY attempt')]
    path = ROOT / 'results' / method / (task + '.sqlite')
    store = TaskStore(path, dict(campaign=signature, task_id=task, method=method, seed=1))
    try:
        if store.get('completion') or store.get('paused'):
            return False
        os.environ['ML_QWEN_REQUEST_NAMESPACE'] = str(path)
        os.environ.pop('ML_SESSION_DIR', None)
        torch.manual_seed(settings['seed'])
        space = cs_from_spec(json.loads((ROOT / 'assets/schema.json').read_text()))
        client = HuggingFaceQwenClient(settings['model_identity']['base'], settings['model_identity']['adapter'],
                                      temperature=1., max_new_tokens=2048, enable_thinking=False)
        extractor = GPTConfigurationExtractor(max_tokens=2048, timeout=60, max_calls=100,
            budget_path=ROOT / 'results' / method / (task + '.extractor.json'))
        resolver = StrictRecommendationResolver(space, extractor, default_on_error=True)

        def record(decision):
            optimizer._decisions.append(copy.deepcopy(decision))
            store.put('draft', optimizer._decisions)

        optimizer = BOLTTaskSetOptimizer(space, starts, record, seed=1) if method == 'bolt' else \
            SemanticOptOptimizer(space, client, resolver, context_for(ROOT, task, space, settings), record)
        optimizer._decisions = []

        def evaluator(config, checkpoint):
            with evaluation_slot(ROOT, worker['host'], settings, method):
                request = dict(campaign=str(ROOT), database=str(path), task_id=task,
                    configuration=config, threads=1, scratch_root=settings['scratch_root'])
                return run_bounded([settings['worker_python'], '-B', str(ROOT / 'code/evaluate_taskset.py')],
                    request, settings['evaluation_timeout_seconds'], checkpoint)
        try:
            settle_task(store, optimizer, client, extractor, evaluator, 100, stop_after=1)
        except (InfrastructureError, SharedInferenceError) as exc:
            store.put('paused', dict(error=str(exc), at=time.time(), worker=worker['name']))
            print(json.dumps(dict(event='paused', task=task, method=method, error=str(exc))), flush=True)
        return True
    finally:
        store.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', choices=['LLMOptimizer2','LLMOptimizer4'], required=True)
    p.add_argument('--index', type=int, required=True)
    args = p.parse_args()
    settings = json.loads((ROOT / 'settings.json').read_text())
    signature = verify_campaign(ROOT)
    require_live_gates(ROOT)
    pool = settings['cpu_pools'][args.host]
    cpu = pool['cpus'][args.index % len(pool['cpus'])]
    os.sched_setaffinity(0, {cpu})
    os.nice(8)
    worker = dict(name=f'{args.host}.{args.index}', host=args.host, cpus=[cpu])
    os.environ.update(SEMANTICOPT_HOST=args.host, ML_RUN_ID=settings['run_id'],
        ML_QWEN_POOL_CONFIG=str(ROOT / 'services/pool.json'), CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    tasks = json.loads((ROOT / 'assets/tasks.json').read_text())
    # Even split; idle capacity may be borrowed when the preferred method has no claimable tasks.
    methods = ['bolt','semanticopt'] if args.index % 2 == 0 else ['semanticopt','bolt']
    print(json.dumps(dict(event='started', pid=os.getpid(), worker=worker, methods=methods)), flush=True)
    while True:
        outstanding = False
        ran = False
        for method in methods:
            for task in tasks:
                task_id = task['task_id']
                if status(ROOT / 'results' / method / (task_id + '.sqlite')) != 'pending':
                    continue
                outstanding = True
                try:
                    if run_task(task_id, method, worker, settings, signature):
                        ran = True
                        break
                except BlockingIOError:
                    continue
                except Exception:
                    # Preserve evidence; never silently switch optimizer or retry an unknown oracle.
                    print(traceback.format_exc(), flush=True)
                    raise
            if ran:
                break
        if not outstanding:
            break
        if not ran:
            time.sleep(15)


if __name__ == '__main__':
    main()
