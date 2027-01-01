"""Real native-template stock-Qwen generations and trained-FSBO/author-VAE canary."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'query_deps')]
from backends import LLM,FSBO
from query_data import canonicalize,parse_action,plan_key
from query_protocol import atomic,digest


def main():
    recipe=json.loads((ROOT/'recipe.json').read_text())
    task='CEB_10A19'
    def probe(index):
        client=LLM(recipe,'warm_start',f'http://127.0.0.1:{22100+index}')
        request=dict(task=task,stage='warm_start',attempt=index,seed=7123+index)
        response=client(request)
        plan=parse_action(response['text'],task)
        return dict(replica=index,task=task,plan=plan,generation=response['generation'],
                    wall_seconds=response['finished_at']-response['started_at'])
    with ThreadPoolExecutor(max_workers=4) as executor:
        generations=list(executor.map(probe,range(4)))
    source=ROOT/'assets/training_canary.json'
    fixture=json.loads(source.read_text())
    assert fixture['task']==task and fixture['split']=='train800'
    rows=fixture['rows']
    assert len(rows)==5 and all(not r['censored'] for r in rows)
    for row in rows:canonicalize(task,row['plan'],strict=True)
    fsbo=FSBO(recipe,task,rows)
    try:
        proposal=fsbo(rows,51351,count=1)
        assert proposal['plans'], 'No valid FSBO proposals from model canary'
        for plan in proposal['plans']:canonicalize(task,plan,strict=True)
    finally:fsbo.close()
    atomic(ROOT/'evidence/model_canary.json',dict(passed=True,at=time.time(),
        task=task,split='train800',generations=generations,fsbo=proposal,
        fsbo_weights_sha256=digest(json.loads((ROOT/'fsbo_recipe.json').read_text())['fsbo_weights']),
        author_vae_sha256=recipe['frozen_author_vae_sha256'],heldout_oracle_calls=0,
        history_source=str(source),history_source_sha256=digest(source)))
    print(json.dumps(dict(passed=True,replicas=len(generations),fsbo_valid_proposals=len(proposal['plans']),
                         generation_seconds=[r['wall_seconds'] for r in generations])),flush=True)


if __name__=='__main__':main()
