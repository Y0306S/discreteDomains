#!/usr/bin/env python3
"""Generate fresh cohort warm starts, with a durable raw record for every sample.

No SQL/APEX calls happen here. No random/mutation fallback is permitted. This
process holds its domain lock and leaves incomplete tasks outside the BO gate.
"""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

from online_common import ROOT, STATIC_QUERY, STATIC_PEPTIDE, atomic, cohort, generation_dir, model_dir, seed_for, sha


def validate(domain, task, text, reference=None):
    def unique(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('duplicate JSON key')
            result[k] = v
        return result
    value = json.loads(text.strip(), object_pairs_hook=unique)
    if domain == 'query':
        from query_data import parse_action, plan_key, definition
        from workload.workloads import WorkloadSpec, OracleCodec
        from oracle.oracle import plan_has_crossjoin
        plan = parse_action(text, task)
        spec = WorkloadSpec.from_definition(definition(task)[0], OracleCodec.Aliases)
        if plan_has_crossjoin(spec, list(plan)):
            raise ValueError('cross join')
        return {'plan':plan}, plan_key(plan)
    from Levenshtein import distance
    if not isinstance(value, dict) or set(value) != {'sequence'}:
        raise ValueError('exactly one sequence field required')
    seq = value['sequence']
    if not isinstance(seq, str) or not seq or len(seq)>30 or seq.count('C')>1 or any(c not in 'ACDEFGHIKLMNPQRSTVWY' for c in seq):
        raise ValueError('sequence constraints')
    if 1-distance(seq, reference)/len(reference) < .75:
        raise ValueError('reference similarity')
    return value, seq


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--domain', choices=['query','peptide'], required=True)
    ap.add_argument('--cohort', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--maximum-samples', type=int, default=25000)
    args=ap.parse_args()
    folder=generation_dir(args.domain,args.cohort); folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'generation.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.set_num_threads(4)
    # Exact training-message functions; no outcome from the new cohort is used.
    from online_prompts import query_messages, peptide_messages
    sys.path.insert(0,'/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
    if args.domain=='query':
        import query_data
        old_cfg=json.loads((STATIC_QUERY/'recipe.json').read_text())
        old_pool=json.loads(Path(old_cfg['pool_path']).read_text())['tasks']
    else:
        refs=json.loads((STATIC_PEPTIDE/'recipe.json').read_text())['references']
    modelpath=model_dir(args.domain,args.cohort)
    identity={'model':str(modelpath),'weights_sha256':sha(modelpath/'model.safetensors'),
              'domain':args.domain,'cohort':args.cohort,'tasks':cohort(args.domain,args.cohort),
              'code_sha256':sha(__file__),'sampling':{'temperature':.9,'top_p':.9,'top_k':50},
              'target_per_task':20 if args.domain=='query' else 250,
              'query_shared_original_starts':30 if args.domain=='query' else 0,
              'batch_size':args.batch_size,'maximum_samples':args.maximum_samples}
    ip=folder/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:
        raise ValueError('generation identity changed')
    atomic(ip,identity)
    atomic(folder/'status.json',{'status':'loading_model','at':time.time()})
    model, info=Qwen3_5ForConditionalGeneration.from_pretrained(modelpath,
        local_files_only=True,dtype=torch.bfloat16,device_map='auto',attn_implementation='sdpa',output_loading_info=True)
    if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
        raise RuntimeError(str(info))
    model.eval()
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
    atomic(folder/'model_loaded.json',{'identity':identity,'loading_info':{k:list(v) if isinstance(v,set) else v for k,v in info.items()},'at':time.time()})
    for task in identity['tasks']:
        target=folder/(task+'.json')
        if target.exists():
            old=json.loads(target.read_text())
            assert old['identity']==identity and len(old['items'])==identity['target_per_task']
            continue
        db=sqlite3.connect(folder/(task+'.sqlite'),timeout=120)
        db.execute('PRAGMA journal_mode=TRUNCATE'); db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS samples (attempt INTEGER PRIMARY KEY, seed INTEGER NOT NULL, text TEXT NOT NULL, accepted TEXT, error TEXT)')
        if args.domain=='query':
            reference=None
            messages=query_messages(task,query_data.task_description(task),[])[:2]
            excluded={query_data.plan_key(x['plan']) for x in old_pool[task]}
            assert len(old_pool[task])==len(excluded)==30
        else:
            reference=refs[task]; messages=peptide_messages(task,reference,'')[:2]; excluded=set()
        seen=set(excluded); items=[]
        for attempt,seed,text,accepted,error in db.execute('SELECT * FROM samples ORDER BY attempt'):
            if accepted:
                value,key=validate(args.domain,task,text,reference)
                assert key not in seen
                seen.add(key); items.append(dict(value,attempt=attempt,seed=seed))
        attempt=db.execute('SELECT COALESCE(MAX(attempt)+1,0) FROM samples').fetchone()[0]
        prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tok(prompt,return_tensors='pt').to(model.device)
        prompt_sha=__import__('hashlib').sha256(prompt.encode()).hexdigest()
        while len(items)<identity['target_per_task'] and attempt<args.maximum_samples:
            if (ROOT/'STOP').exists():
                return
            count=min(args.batch_size,identity['target_per_task']-len(items),args.maximum_samples-attempt)
            batch={k:v.repeat(count,1) for k,v in inputs.items()}
            seed=seed_for(args.domain,args.cohort,task,attempt)
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                output=model.generate(**batch,max_new_tokens=1024 if args.domain=='query' else 128,
                    do_sample=True,temperature=.9,top_p=.9,top_k=50,use_cache=True,
                    pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            texts=tok.batch_decode(output[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
            with db:
                for text in texts:
                    value=None; error=None
                    try:
                        value,key=validate(args.domain,task,text,reference)
                        if key in seen: raise ValueError('duplicate')
                    except (ValueError,TypeError,KeyError,IndexError,AssertionError) as exc:
                        error=str(exc); value=None
                    if value is not None:
                        seen.add(key);items.append(dict(value,attempt=attempt,seed=seed))
                    db.execute('INSERT INTO samples VALUES (?,?,?,?,?)',
                        (attempt,seed,text,json.dumps(value) if value is not None else None,error))
                    attempt+=1
            atomic(folder/'status.json',{'status':'generating','task':task,'accepted':len(items),'samples':attempt,'target':identity['target_per_task'],'at':time.time()})
            print(json.dumps({'task':task,'accepted':len(items),'samples':attempt}),flush=True)
        db.close()
        if len(items)!=identity['target_per_task']:
            atomic(folder/(task+'.failed.json'),{'reason':'sample_limit','accepted':len(items),'samples':attempt,'at':time.time()})
            continue
        atomic(target,{'task':task,'identity':identity,'items':items,'messages':messages,
            'prompt_sha256':prompt_sha,'reference':reference,'samples':attempt,'evaluated':False,'at':time.time()})
    complete=all((folder/(t+'.json')).exists() for t in identity['tasks'])
    atomic(folder/'status.json',{'status':'complete' if complete else 'incomplete','tasks':50,
        'complete_tasks':sum((folder/(t+'.json')).exists() for t in identity['tasks']),'at':time.time()})
    if not complete: raise RuntimeError('Incomplete cohort; training gate remains closed')


if __name__=='__main__':
    main()
