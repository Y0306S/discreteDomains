#!/usr/bin/env python3
"""One isolated real evaluation. Invoked only by the explicitly launched worker."""

import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from campaign_io import save_child_result, save_child_scratch, sha


def main():
    request = json.load(sys.stdin)
    root = Path(request['campaign'])
    settings = json.loads((root / 'settings.json').read_text())
    started = time.monotonic()
    scratch = Path(settings['scratch_root'])
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='taskset-semanticopt-', dir=scratch) as directory:
        directory = Path(directory)
        save_child_scratch(request['database'], directory)
        runtime = directory / 'runtime'
        (runtime / 'task_set/optimizers/configs').mkdir(parents=True, exist_ok=True)
        for name, checksum in json.loads((root / 'assets/runtime_files.json').read_text()).items():
            target = runtime / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = Path(settings['runtime_template']) / name
            if sha(source) != checksum:
                raise RuntimeError('Pinned TaskSet runtime changed: ' + name)
            shutil.copyfile(source, target)
        os.environ.update(TASKSET_RUNTIME_ROOT=str(runtime), TASKSET_EVAL_DIR=str(root / 'code/eval'),
            TASKSET_EVAL_PYTHON=settings['taskset_python'], CUDA_VISIBLE_DEVICES='',
            TASKSET_WORKER_THREADS=str(request['threads']), TASKSET_EVAL_THREADS=str(request['threads']),
            KMP_AFFINITY='disabled', KMP_SETTINGS='0', OMP_PROC_BIND='false')
        from mindware.domains.dlhpo.taskset_oracle import evaluate_taskset_config
        from mindware.domains.dlhpo.taskset_space import decode_taskset_config
        payload = decode_taskset_config(request['configuration'])
        log_path = directory / 'evaluation.log'
        with log_path.open('w+') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                measured = evaluate_taskset_config(task_id=request['task_id'], **payload,
                    work_dir=directory / 'oracle', baseline_cache=root / 'assets/task_baselines.json',
                    training_steps=settings['training_steps'], eval_every_n=settings['eval_every_n'],
                    num_replicas=settings['num_replicas'], objective_metric=settings['objective_metric'],
                    warm_timeout=settings['evaluation_timeout_seconds'],
                    replica_timeout=settings['evaluation_timeout_seconds'])
                success = measured.feasible and math.isfinite(measured.objective)
                info = measured.info
                result = dict(status='success' if success else 'failure', info=info,
                              artifact=measured.artifact)
                if success:
                    result.update(objective=float(measured.objective), perf=-float(measured.objective),
                                  normalized_score=1.0 - float(measured.objective))
                elif any(row.get('status') == 'timeout' for row in info.get('replica_details', [])) \
                        or 'timed out' in str(info.get('error', '')).lower():
                    result['status'] = 'timeout'
            except Exception as exc:
                result = dict(status='failure', error=f'{type(exc).__name__}: {exc}')
            failure_text = json.dumps(result).lower()
            if result['status'] != 'success' and any(text in failure_text for text in
                    ('disk quota exceeded', 'no space left', 'cannot allocate memory',
                     'out of memory', 'resource temporarily unavailable', 'baseline:',
                     'not found in configs', 'no such file or directory', 'modulenotfounderror', 'importerror')):
                result['status'] = 'infrastructure_error'
            result['elapsed_seconds'] = time.monotonic() - started
            log.flush()
            log.seek(max(0, log.tell() - 65536))
            result['evaluation_log_tail'] = log.read()
        save_child_result(request['database'], result)


if __name__ == '__main__':
    main()
