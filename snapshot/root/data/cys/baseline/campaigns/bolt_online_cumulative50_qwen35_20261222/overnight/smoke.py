"""One inference smoke check, explicitly excluded from experiment outputs."""
import argparse
import json
import os
import sys
import time
from common import *

parser = argparse.ArgumentParser()
parser.add_argument('--domain', required=True)
args = parser.parse_args()
sys.path.insert(0, str(OLD / 'code'))
sys.path.insert(0, str(ROOT))
import torch
from hf_qwen_client import HuggingFaceQwenClient
torch.set_num_threads(1)
task = cohort_tasks(args.domain, 3)[0]
if args.domain == 'query':
    sys.path.insert(0, '/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
    from online_prompts import query_messages
    import query_data
    from generate_online import validate
    messages = query_messages(task, query_data.task_description(task), [])[:2]
    model = ROOT / 'round1/training/query_model'
else:
    from bolt_prompt import build_messages
    from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
    from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor, StrictRecommendationResolver
    space = cs_from_spec(read(OLD / 'assets/schema.json'))
    profile = read(OLD / 'assets/task_specs.json')[task]
    messages = build_messages(task, {'task_family':profile['task_family'], 'spec':profile['task_spec']}, space, {})[:-1]
    model = ROOT / 'round2/taskset/training/model'
client = HuggingFaceQwenClient(str(model), temperature=.9 if args.domain == 'query' else 1.,
    max_new_tokens=1024 if args.domain == 'query' else 512, top_p=.9, top_k=50, enable_thinking=False)
client.max_input_tokens = 16384
started = time.time()
text = client.complete_messages(messages, use_s1b_template=False)
record = dict(domain=args.domain, task=task, model=str(model), raw_text=text,
    smoke_only=True, excluded_from_experiment=True, sql_evaluations=0,
    elapsed=time.time() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(), at=time.time())
try:
    if args.domain == 'query':
        value, key = validate('query', task, text)
    else:
        resolver = StrictRecommendationResolver(space, GPTConfigurationExtractor(
            max_tokens=2048, timeout=60, max_calls=1), default_on_error=True)
        value = dict(resolver.resolve(text))
    record.update(valid=True, value=value)
except Exception as exc:
    record.update(valid=False, validation_error=str(exc))
atomic(OPS / 'validation' / (args.domain + '_gpu_smoke.json'), record)
print(json.dumps(record), flush=True)
