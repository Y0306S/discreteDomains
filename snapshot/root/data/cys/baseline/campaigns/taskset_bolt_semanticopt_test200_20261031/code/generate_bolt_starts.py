"""Generate this campaign's own 200 x 10 ML-protocol BOLT starts, resumably."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from campaign_io import TaskStore, canonical, sha
from bolt_prompt import build_messages

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task-limit', type=int, default=200)
    args = p.parse_args()
    lock = (ROOT / 'services/bolt_generator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.sched_setaffinity(0, {53})
    import torch
    torch.cuda.set_per_process_memory_fraction(48 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    from hf_qwen_client import HuggingFaceQwenClient
    from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
    from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
    settings = json.loads((ROOT / 'settings.json').read_text())
    space = cs_from_spec(json.loads((ROOT / 'assets/schema.json').read_text()))
    profiles = json.loads((ROOT / 'assets/task_specs.json').read_text())
    tasks = sorted(json.loads((ROOT / 'assets/tasks.json').read_text()), key=lambda t: t['historical_mean_seconds'])
    client = HuggingFaceQwenClient(settings['bolt']['model'], temperature=1., max_new_tokens=512, enable_thinking=False)
    client._ensure_loaded()
    client.max_input_tokens = 16384
    print(canonical(dict(event='model_ready', pid=os.getpid(), model=settings['bolt']['model'])), flush=True)
    manifest = {}
    for task in tasks[:args.task_limit]:
        task_id = task['task_id']
        store = TaskStore(ROOT / 'starts' / (task_id + '.sqlite'), dict(task_id=task_id, model=settings['bolt']['model'], protocol='ml10-temp1-tokens512-v1'))
        try:
            extractor = GPTConfigurationExtractor(**{k: settings['extractor'][v] for k,v in
                [('max_tokens','max_tokens'),('timeout','timeout'),('max_calls','max_calls_per_task')]},
                budget_path=ROOT / 'starts' / (task_id + '.extractor.json'))
            resolver = StrictRecommendationResolver(space, extractor, default_on_error=True)
            profile = profiles[task_id]
            messages = build_messages(task_id, dict(task_family=profile['task_family'], spec=profile['task_spec']), space, {})[:-1]
            for index in range(len(store.rows()), 10):
                saved = store.get('rng')
                if saved:
                    state = torch.tensor(list(base64.b64decode(saved)), dtype=torch.uint8)
                    torch.cuda.set_rng_state(state, 0)
                else:
                    torch.manual_seed(1)
                    torch.cuda.manual_seed_all(1)
                # The pre-draw state remains durable until the complete response and repair commit.
                # A crash replays this same stochastic draw, never advances the generation budget.
                raw = client.complete_messages(messages, use_s1b_template=False)
                config = dict(resolver.resolve(raw))
                space.check_configuration(__import__('ConfigSpace').Configuration(space, values=config))
                rng = base64.b64encode(bytes(torch.cuda.get_rng_state(0).tolist())).decode()
                row = dict(index=index + 1, config=config, raw_text=raw, repair=resolver.last_record,
                           generation=client.last_generation, extractor_calls=extractor.calls)
                with store.db:
                    store.db.execute('INSERT INTO rounds VALUES (?,?)', (index+1, canonical(row)))
                    store.db.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('rng', canonical(rng)))
                print(canonical(dict(event='start', task=task_id, index=index+1, generation=client.last_generation)), flush=True)
            rows = store.rows()
            store.put('completion', dict(starts=10, status='complete'))
            manifest[task_id] = rows
        finally:
            store.close()
    if len(manifest) == 200:
        assert sum(map(len, manifest.values())) == 2000
        temp = ROOT / 'starts/manifest.json.tmp'
        temp.write_text(canonical(dict(protocol=settings['bolt'], tasks=manifest)))
        temp.replace(ROOT / 'starts/manifest.json')
        (ROOT / 'starts/COMPLETE.json').write_text(canonical(dict(tasks=200, starts=2000,
            sha256=sha(ROOT / 'starts/manifest.json'), completed_at=time.time())))
    print(canonical(dict(event='finished', tasks=len(manifest), starts=sum(map(len,manifest.values())))), flush=True)


if __name__ == '__main__':
    main()
