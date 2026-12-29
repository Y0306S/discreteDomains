"""Exercise three simultaneous model generations per GPU; never execute SQL."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import load,atomic
from evaluate import query_setup
from batch import batch_messages,parse_batch,accept_candidates
from qwen_inference_transport import http_json,digest


def sample(index):
    recipe=load(ROOT/'recipe.json')
    task=recipe['query']['test'][index]
    context,initial,validate,_=query_setup(task,recipe['query'],24800)
    messages=batch_messages(context,initial,[],750,10,[],[],32,10)
    identity=recipe['query']['identity']
    body=dict(identity=identity,task=f'validation-only-{index}',messages=messages,
        use_s1b_template=False,settings=dict(recipe['generation'],max_new_tokens=16384),
        rng=dict(version=1,identity=identity,counter=0,cuda_rng=None,seed=42+index),
        run_id='validation-only-no-SQL')
    body['request_id']=digest(body)
    started=time.time()
    result=http_json(f'http://127.0.0.1:{29300+index}/generate',body,timeout=1800)
    try:
        candidates=parse_batch(result['text'])
        accepted,errors=accept_candidates(candidates,validate,
            {json.dumps(r['configuration'],sort_keys=True,separators=(',',':')) for r in initial},10)
    except Exception as exc:
        accepted=[];errors=[dict(error=str(exc))]
    atomic(ROOT/'operations/canary'/f'replica{index:02}.json',dict(validation_only=True,
        excluded_from_experiment=True,sql_evaluations=0,task=task,response=result,
        accepted=accepted,errors=errors,elapsed_seconds=time.time()-started))
    return dict(replica=index,accepted=len(accepted),elapsed_seconds=time.time()-started,
                peak_reserved_gib=result['peak_reserved_gib'])


if __name__=='__main__':
    # Build/import query contexts first so native module imports are serialized.
    recipe=load(ROOT/'recipe.json')
    query_setup(recipe['query']['test'][0],recipe['query'],24800)
    with ThreadPoolExecutor(max_workers=12) as pool:
        results=list(pool.map(sample,range(12)))
    atomic(ROOT/'operations/gpu_canary.json',dict(status='passed',sql_evaluations=0,
        excluded_from_experiment=True,replicas=results,at=time.time()))
    print(json.dumps(results),flush=True)
