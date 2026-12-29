"""Additional coordinators reuse the frozen task runner and oracle unchanged."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import run_campaign_worker as runner
from campaign_io import require_live_gates, verify_campaign
from cpu_admission import evaluation_slot

CPUS = {'LLMOptimizer2': list(range(57, 62)), 'LLMOptimizer4': list(range(46, 64))}
OFFSETS = {'LLMOptimizer2': 32, 'LLMOptimizer4': 33}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', choices=list(CPUS), required=True)
    parser.add_argument('--extra-index', type=int, required=True)
    parser.add_argument('--cpu', type=int, help='Verified affinity released by the source pool')
    args = parser.parse_args()
    settings = json.loads((ROOT / 'settings.json').read_text())
    signature = verify_campaign(ROOT)
    require_live_gates(ROOT)
    if not 0 <= args.extra_index < len(CPUS[args.host]):
        raise ValueError('Extra worker index exceeds the host allocation')
    index = OFFSETS[args.host] + args.extra_index
    lock = (ROOT / f'services/released_cpu_worker.{args.host}.{index}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cpu = CPUS[args.host][args.extra_index] if args.cpu is None else args.cpu
    primary = settings['cpu_pools'][args.host]
    if cpu in primary['cpus'][:primary['max_new_workers']]:
        raise RuntimeError('Released worker affinity overlaps a primary coordinator')
    if cpu not in os.sched_getaffinity(0):
        raise RuntimeError('Requested released CPU is unavailable')
    os.sched_setaffinity(0, {cpu})
    os.nice(8)
    worker = dict(name=f'{args.host}.{index}', host=args.host, cpus=[cpu])
    os.environ.update(SEMANTICOPT_HOST=args.host, ML_RUN_ID=settings['run_id'],
        ML_QWEN_POOL_CONFIG=str(ROOT / 'services/pool.json'), CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    # Preserve the existing admission pool. This small additional pool measures
    # total host usage, including original workers, GPU services and RGPE fits.
    # Its maximum plus the primary pool fits quota after the existing reserves.
    extra_settings = copy.deepcopy(settings)
    extra_host = args.host + '_released'
    extra_settings['cpu_pools'][extra_host] = dict(settings['cpu_pools'][args.host],
        initial_workers=1, max_new_workers=len(CPUS[args.host]))

    def released_slot(root, host, unused_settings, method):
        return evaluation_slot(root, extra_host, extra_settings, method)

    runner.evaluation_slot = released_slot
    methods = ['bolt', 'semanticopt'] if index % 2 == 0 else ['semanticopt', 'bolt']
    tasks = json.loads((ROOT / 'assets/tasks.json').read_text())
    print(json.dumps(dict(event='started', pid=os.getpid(), worker=worker,
                          methods=methods, admission_pool=extra_host)), flush=True)
    while True:
        outstanding = ran = False
        for method in methods:
            for task in tasks:
                task_id = task['task_id']
                if runner.status(ROOT / 'results' / method / (task_id + '.sqlite')) != 'pending':
                    continue
                outstanding = True
                try:
                    if runner.run_task(task_id, method, worker, settings, signature):
                        ran = True
                        break
                except BlockingIOError:
                    continue
            if ran:
                break
        if not outstanding:
            return
        if not ran:
            time.sleep(15)


if __name__ == '__main__':
    main()
