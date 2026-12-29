#!/usr/bin/env python3
"""Task-locked BOLT generation; raw samples commit before published completion.

Policy amendment: query cap200 then native random-valid fill. Peptide remains
model-only, with an additional 25000-sample continuation for exhausted journals.
No scoring, SQL execution, training, or optimizer evaluations occur here.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import sys
import time
import traceback

from online_common import ROOT, STATIC_QUERY, STATIC_PEPTIDE, atomic, cohort, generation_dir, model_dir, seed_for, sha
from generate_online import validate
from online_prompts import query_messages, peptide_messages

OPS = ROOT/'parallel_generation_20261223'
QUERY_CODE = '/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code'
RANDOM_CODE = '/root/data/cys/baseline/campaigns/query_our_fsbo_test200_20261116/batch_code'
sys.path.insert(0, QUERY_CODE)
STOPPING = False

def stop(*_):
    global STOPPING
    STOPPING = True


def stopping():
    return STOPPING or (OPS/'STOP').exists()


def data(domain, task):
    if domain == 'query':
        import query_data
        cfg=json.loads((STATIC_QUERY/'recipe.json').read_text())
        rows=json.loads(Path(cfg['pool_path']).read_text())['tasks'][task]
        seen={query_data.plan_key(r['plan']) for r in rows}
        assert len(rows)==len(seen)==30
        return None, query_messages(task,query_data.task_description(task),[])[:2], seen
    reference=json.loads((STATIC_PEPTIDE/'recipe.json').read_text())['references'][task]
    return reference, peptide_messages(task,reference,'')[:2], set()


def replay(db, domain, task, reference, excluded):
    items=[]; seen=set(excluded)
    for attempt,seed,text,accepted,error in db.execute('SELECT * FROM samples ORDER BY attempt'):
        if accepted is not None:
            value,key=validate(domain,task,text,reference)
            if value != json.loads(accepted) or key in seen:
                raise ValueError('Saved accepted sample failed replay')
            seen.add(key)
            meta=db.execute('SELECT replica,policy FROM provenance WHERE attempt=?',(attempt,)).fetchone()
            items.append(dict(value,attempt=attempt,seed=seed,source='trained_warm_start_model',
                generation_policy=meta[1] if meta else 'original_serial', replica=meta[0] if meta else None))
    return items, seen


def random_fill(task, folder, items, seen, manifest_hash, max_draws=10000):
    import query_data
    # Import the exact native random proposer used by the offline experiment.
    sys.path.append(RANDOM_CODE)
    from random_plans import query_proposal
    path=folder/(task+'.random_fallback.json')
    saved=json.loads(path.read_text()) if path.exists() else dict(task=task,draws=0,items=[],policy_sha256=manifest_hash)
    if saved['policy_sha256'] != manifest_hash:
        raise ValueError('Random fallback policy changed')
    for row in saved['items']:
        value,key=validate('query',task,json.dumps({'plan':row['plan']}))
        if key in seen:
            raise ValueError('Repeated saved random fallback')
        seen.add(key); items.append(row)
    definition,codec,_,_=query_data.definition(task)
    while len(items)<20 and saved['draws']<max_draws and not stopping():
        draw=saved['draws']; seed=seed_for('online_random_fill',2,task,draw)
        try:
            raw=query_proposal(definition,codec,random.Random(seed))['plan']
            value,key=validate('query',task,json.dumps({'plan':raw}))
            if key in seen:
                raise ValueError('duplicate')
        except (ValueError,TypeError,KeyError,IndexError,AssertionError):
            pass
        else:
            row=dict(value,source='random_valid_fallback',random_seed=seed,random_draw=draw,
                     validated=True,evaluated=False,cross_join=False,policy_sha256=manifest_hash)
            seen.add(key); items.append(row); saved['items'].append(row)
        saved['draws']+=1
        atomic(path,saved)
    return items


class Worker:
    def __init__(self,args):
        self.args=args; self.model=None; self.tok=None; self.domain=None
        self.status_path=OPS/'workers'/f'{args.worker}.json'
        self.manifest=json.loads((OPS/'manifest.json').read_text())
        self.manifest_hash=sha(OPS/'manifest.json')
        self.locks=[]
        for domain in ['query','peptide']:
            f=(generation_dir(domain)/'generation.lock').open('a')
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            self.locks.append(f)
        self.state('starting')

    def state(self,status,**extra):
        atomic(self.status_path,dict(status=status,worker=self.args.worker,pid=os.getpid(),
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),domain=self.domain,at=time.time(),**extra))

    def load(self,domain):
        if self.domain == domain:
            return
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.model=None; self.tok=None; gc.collect(); torch.cuda.empty_cache()
        self.domain=domain; self.state('loading_model')
        self.model,info=Qwen3_5ForConditionalGeneration.from_pretrained(model_dir(domain,2),
            local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},
            attn_implementation='sdpa',output_loading_info=True)
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
            raise RuntimeError(str(info))
        self.model.eval()
        self.tok=AutoTokenizer.from_pretrained(model_dir(domain,2),local_files_only=True)
        self.state('model_ready',allocated_bytes=torch.cuda.memory_allocated(),
                   loading_info={k:list(v) if isinstance(v,set) else v for k,v in info.items()})

    def task(self,domain,task):
        folder=generation_dir(domain); target=folder/(task+'.json')
        if target.exists():
            return
        identity=json.loads((folder/'identity.json').read_text())
        if identity != self.manifest['previous_identities'][domain]:
            raise ValueError('Original identity changed')
        reference,messages,excluded=data(domain,task)
        with sqlite3.connect(folder/(task+'.sqlite'),timeout=120) as db:
            db.execute('PRAGMA journal_mode=TRUNCATE'); db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS samples (attempt INTEGER PRIMARY KEY, seed INTEGER NOT NULL, text TEXT NOT NULL, accepted TEXT, error TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS provenance (attempt INTEGER PRIMARY KEY, replica TEXT NOT NULL, policy TEXT NOT NULL)')
            items,seen=replay(db,domain,task,reference,excluded)
            attempt=db.execute('SELECT COALESCE(MAX(attempt)+1,0) FROM samples').fetchone()[0]
            cap=200 if domain=='query' else self.manifest['peptide_maximum_samples']
            target_count=20 if domain=='query' else 250
            # A sample-limit marker records a bounded task failure, not a worker failure.
            if attempt>=cap and len(items)<target_count and domain=='peptide':
                return
            prompt_sha=None
            if len(items)<target_count and attempt<cap and not stopping():
                self.load(domain)
                import torch
                prompt=self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
                inputs=self.tok(prompt,return_tensors='pt').to(self.model.device)
                while len(items)<target_count and attempt<cap and not stopping():
                    count=min(self.args.batch_size,target_count-len(items),cap-attempt)
                    seed=seed_for(domain,2,task,attempt)
                    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    batch={k:v.repeat(count,1) for k,v in inputs.items()}
                    with torch.inference_mode():
                        output=self.model.generate(**batch,max_new_tokens=1024 if domain=='query' else 128,
                            do_sample=True,temperature=.9,top_p=.9,top_k=50,use_cache=True,
                            pad_token_id=self.tok.pad_token_id,eos_token_id=self.tok.eos_token_id)
                    texts=self.tok.batch_decode(output[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
                    with db:
                        for text in texts:
                            value=None; error=None
                            try:
                                value,key=validate(domain,task,text,reference)
                                if key in seen: raise ValueError('duplicate')
                            except (ValueError,TypeError,KeyError,IndexError,AssertionError) as exc:
                                value=None; error=str(exc)
                            if value is not None:
                                seen.add(key);items.append(dict(value,attempt=attempt,seed=seed,
                                    source='trained_warm_start_model',generation_policy=self.manifest_hash,replica=self.args.worker))
                            db.execute('INSERT INTO samples VALUES (?,?,?,?,?)',
                                (attempt,seed,text,json.dumps(value) if value is not None else None,error))
                            db.execute('INSERT INTO provenance VALUES (?,?,?)',(attempt,self.args.worker,self.manifest_hash))
                            attempt+=1
                    self.state('generating',task=task,accepted=len(items),samples=attempt,target=target_count)
                    print(json.dumps(dict(task=task,accepted=len(items),samples=attempt,at=time.time())),flush=True)
                    del output,batch
            if domain=='query' and len(items)<target_count and not stopping():
                self.state('random_valid_fallback',task=task,accepted=len(items),samples=attempt)
                random_fill(task,folder,items,seen,self.manifest_hash)
            if len(items)!=target_count:
                if not stopping():
                    atomic(folder/(task+'.failed.json'),dict(reason='sample_limit',accepted=len(items),samples=attempt,
                        policy_sha256=self.manifest_hash,at=time.time()))
                self.state('paused' if stopping() else 'task_sample_limit',task=task,accepted=len(items),samples=attempt)
                return
            # Revalidate every published row, including fallback and journal replay.
            final_seen=set(excluded)
            for row in items:
                keyname='plan' if domain=='query' else 'sequence'
                _,key=validate(domain,task,json.dumps({keyname:row[keyname]}),reference)
                if key in final_seen: raise ValueError('Final duplicate')
                final_seen.add(key)
            amended=dict(identity,previous_identity_sha256=sha(folder/'identity.json'),
                amendment_sha256=self.manifest_hash,batch_size=self.args.batch_size,
                maximum_samples=cap,code_sha256=self.manifest['code_sha256'])
            atomic(target,dict(task=task,identity=amended,items=items,messages=messages,
                prompt_sha256=prompt_sha,reference=reference,samples=attempt,evaluated=False,
                historical_attempts_above_cap=max(0,attempt-cap),
                model_plans=sum(r['source']=='trained_warm_start_model' for r in items),
                random_fallback_plans=sum(r['source']=='random_valid_fallback' for r in items),at=time.time()))
            failed=folder/(task+'.failed.json')
            if failed.exists():
                dest=OPS/'prior_failure_markers'/(domain+'_'+task+'.json')
                dest.parent.mkdir(exist_ok=True); os.replace(failed,dest)
            self.state('task_complete',task=task,accepted=len(items),samples=attempt)

    def run(self):
        # Workers 0..3 prioritize query then switch their model to peptide.
        domains=['query','peptide'] if self.args.worker<4 else ['peptide']
        for domain in domains:
            for task in cohort(domain):
                if stopping():
                    self.state('paused'); return
                folder=generation_dir(domain)
                if (folder/(task+'.json')).exists(): continue
                lock=(folder/(task+'.parallel.lock')).open('a')
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close(); continue
                try:
                    self.task(domain,task)
                except Exception:
                    atomic(OPS/'errors'/f'{self.args.worker}_{domain}_{task}_{time.time_ns()}.json',
                        dict(task=task,domain=domain,worker=self.args.worker,traceback=traceback.format_exc(),at=time.time()))
                    print(traceback.format_exc(),flush=True)
                    # CUDA errors must restart only this replica, never its peers.
                    raise
                finally:
                    lock.close()
        self.state('queue_scan_complete')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,required=True)
    ap.add_argument('--batch-size',type=int,default=2)
    args=ap.parse_args()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    import torch
    torch.set_num_threads(2)
    Worker(args).run()

if __name__=='__main__': main()
