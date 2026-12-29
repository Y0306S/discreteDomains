"""Paths and durable stage records for the authorized query/TaskSet cycle."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time

OPS = Path(__file__).resolve().parent
ROOT = OPS.parent
TRAIN_PY = '/root/data/cys/envs/openbox_qwen_eval/bin/python'
EVAL_PY = '/root/data/cys/baseline/envs/bl_taskset_lolbo/bin/python'
QUERY_PY = '/root/data/cys/envs/bolt_clean_venv/bin/python'
TRAIN_ENTRY = '/root/data/cys/LLMOptimizer/LlamaFactory/src/train.py'
BASE = '/root/eb-public/huggingface-models/Qwen/Qwen3.5-9B'
OLD = ROOT.parent / 'taskset_bolt_semanticopt_test200_20261031'
QUERY_TEMPLATE = ROOT / 'cohort2/query/evaluation'
TASKSET_TEMPLATE = ROOT / 'round2/taskset/evaluation'
GPU_GROUPS = {'query': [0, 1, 2, 3], 'taskset': [0, 1, 2, 3]}


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def ticks(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def alive(record):
    pid = record.get('pid')
    if not pid:
        return False
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] not in ('Z', 'X') and fields[19] == record.get('start_ticks')
    except (OSError, IndexError):
        return False


def tasks(domain):
    if domain == 'query':
        groups = read(ROOT / 'task_order.json')['domains']['query']['cohorts']
        order = [task for group in groups for task in group]
    else:
        order = list(read('/root/data/cys/baseline/artifacts/taskset_base_qwen_fsbo_test200_20261117/qwen_ws3_test200.json'))
    assert len(order) == len(set(order)) == 200
    return order


def cohort_tasks(domain, cohort):
    assert 1 <= cohort <= 4
    return tasks(domain)[50 * (cohort - 1):50 * cohort]


def evaluation(domain, cohort):
    if domain == 'query':
        return ROOT / f'cohort{cohort}/query/evaluation'
    if cohort == 2:
        return TASKSET_TEMPLATE
    return ROOT / f'cohort{cohort}/taskset/evaluation'


def stage_root(domain, completed_cohorts):
    return OPS / 'stages' / domain / f'train{50 * completed_cohorts}'


def generation(domain, cohort):
    return OPS / 'stages' / domain / f'train{50 * (cohort - 1)}' / 'generation'


def evaluation_progress(domain, cohort, verify=False):
    root = evaluation(domain, cohort)
    done = observations = 0
    failures = []
    for task in cohort_tasks(domain, cohort):
        if domain == 'query':
            path = root / 'runs' / task / 'complete.json'
            if path.exists():
                if verify:
                    saved = read(path)
                    assert saved['identity']['task'] == task
                    assert saved['status'] == 'complete' and len(saved['rows']) == 800
                    assert len(saved['rounds']) == 75 and saved['bolt_evaluations'] == 750
                    assert saved['identity']['recipe_sha256'] == sha(root / 'recipe.json')
                done += 1
                observations += 800
            else:
                progress = root / 'runs' / task / 'progress.json'
                if progress.exists():
                    observations += read(progress).get('rows', 0)
                if (root / 'runs' / task / 'failed.json').exists():
                    failures.append(task)
        else:
            path = root / 'results/bolt' / (task + '.sqlite')
            if not path.exists():
                continue
            with sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=5) as db:
                count = db.execute('SELECT count(*) FROM rounds').fetchone()[0]
                completion = db.execute("SELECT value FROM state WHERE key='completion'").fetchone()
                observations += count
                if completion:
                    assert count == 100 and read_json(completion[0])['attempts'] == 100
                    done += 1
    return dict(complete_tasks=done, tasks=50, observations=observations,
                budget=40000 if domain == 'query' else 5000, failed_tasks=failures)


def read_json(value):
    return json.loads(value)


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def process_env(gpus=''):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PATH=str(Path(TRAIN_PY).parent) + os.pathsep + os.environ.get('PATH', ''),
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', HF_QWEN_DEVICE_MAP='cuda:0', PYTHONUNBUFFERED='1')
