#!/usr/bin/env python3
"""Generate and validate 10 BOLT warm starts per next-cohort TaskSet task."""
import hashlib
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[2]
OLD = Path('/root/data/cys/baseline/campaigns/taskset_bolt_semanticopt_test200_20261031')
sys.path.insert(0, str(OLD / 'code'))
sys.path.insert(0, str(OLD / 'code' / 'mindware'))

from ConfigSpace import Configuration
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
from bolt_prompt import build_messages
from hf_qwen_client import HuggingFaceQwenClient

OUT = HERE / 'warmstarts'
TASKS = json.loads((HERE / 'tasks.json').read_text())
ASSETS = OLD / 'assets'
MODEL = CAMPAIGN / 'round2/taskset/training/model/checkpoint-160'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def main(task_limit=None, task_offset=0, task_stride=1):
    if (OUT / 'COMPLETE.json').exists():
        raise FileExistsError('Warm-start output already complete')
    specs = json.loads((ASSETS / 'task_specs.json').read_text())
    space = cs_from_spec(json.loads((ASSETS / 'schema.json').read_text()))
    client = HuggingFaceQwenClient(str(MODEL), temperature=1.0, max_new_tokens=512,
                                   top_p=0.9, top_k=50, enable_thinking=False)
    client.max_input_tokens = 16384
    client._ensure_loaded()
    manifest = {'model': str(MODEL), 'model_config_sha256': digest(MODEL / 'config.json'),
                'tasks': {}, 'temperature': 1.0, 'max_new_tokens': 512, 'starts_per_task': 10}
    selected = TASKS if task_limit is None else TASKS[:task_limit]
    if task_stride < 1 or not 0 <= task_offset < task_stride:
        raise ValueError('Invalid task shard')
    tasks = selected[task_offset::task_stride]
    for task_id in tasks:
        task_path = OUT / (task_id + '.json')
        if task_path.exists():
            saved = json.loads(task_path.read_text())
            if len(saved) != 10:
                raise ValueError('Existing warm-start file is incomplete: ' + task_id)
            for row in saved:
                space.check_configuration(Configuration(space, values=row['config']))
            manifest['tasks'][task_id] = {'file': str(task_path), 'sha256': digest(task_path), 'starts': len(saved)}
            continue
        profile = specs[task_id]
        messages = build_messages(task_id, {'task_family': profile['task_family'],
                                            'spec': profile['task_spec']}, space, {})[:-1]
        resolver = StrictRecommendationResolver(space, GPTConfigurationExtractor(
            max_tokens=2048, timeout=60, max_calls=1,
            budget_path=OUT / (task_id + '.extractor.json')), default_on_error=True)
        rows = []
        for index in range(10):
            text = client.complete_messages(messages, use_s1b_template=False)
            config = dict(resolver.resolve(text))
            space.check_configuration(Configuration(space, values=config))
            rows.append({'index': index + 1, 'config': config, 'raw_text': text,
                         'repair': resolver.last_record, 'generation': client.last_generation})
            print(json.dumps({'task': task_id, 'start': index + 1}, separators=(',', ':')), flush=True)
        task_path.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        manifest['tasks'][task_id] = {'file': str(task_path), 'sha256': digest(task_path), 'starts': len(rows)}
    assert list(manifest['tasks']) == tasks
    if len(tasks) != len(TASKS):
        print(json.dumps({'partial_tasks': len(tasks), 'starts': len(tasks) * 10}), flush=True)
        return
    if task_stride != 1 or task_offset != 0:
        path = OUT / ('manifest.shard-%02d-of-%02d.json' % (task_offset, task_stride))
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'partial_tasks': len(tasks), 'starts': len(tasks) * 10,
                          'shard': [task_offset, task_stride]}), flush=True)
        return
    manifest_path = OUT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    (OUT / 'COMPLETE.json').write_text(json.dumps({'tasks': len(TASKS), 'starts': len(TASKS) * 10,
        'manifest_sha256': digest(manifest_path), 'completed_at': time.time()}, indent=2) + '\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-limit', type=int)
    parser.add_argument('--task-offset', type=int, default=0)
    parser.add_argument('--task-stride', type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    main(args.task_limit, args.task_offset, args.task_stride)
