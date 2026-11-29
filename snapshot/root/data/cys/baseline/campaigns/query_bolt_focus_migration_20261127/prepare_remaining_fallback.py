"""Audit, back up and stage the nine remaining tasks without executing SQL."""
import fcntl
import pickle
import sqlite3
import sys
from common import *
from prepare_random_fallback import measurements
import random_feasible_fallback as fallback

OUT=ROOT/'random_fallback_20261129'
POLICY=ROOT/'random_feasible_fallback_20261129.json'

def main():
    require_host('LLMOptimizer5')
    os.sched_setaffinity(0,{60})
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(BOLT));sys.path.insert(0,str(OPS))
    import run_lolbo as runner
    runner.validate_pins()
    OUT.mkdir(exist_ok=True)
    tasks=sorted(p.stem for p in (BOLT/'task_pauses').glob('*.json'))
    assert len(tasks)==9 and not (BOLT/'PAUSE').exists()
    locks=[];audits={};policies={}
    for task in tasks:
        folder=BOLT/'runs'/task
        lock=(folder/'task.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
        target=OUT/task;target.mkdir(exist_ok=True)
        backup=target/'runtime.before.sqlite'
        with sqlite3.connect((folder/'runtime.sqlite').as_uri()+'?mode=ro',uri=True) as db:
            before=measurements(db)
            state=pickle.loads(db.execute("SELECT value FROM kv WHERE key='lolbo_state'").fetchone()[0])
            number=len(state['rounds'])+1
            row=db.execute('SELECT value FROM kv WHERE key=?',(f'proposal/{number}',)).fetchone()
            proposal=pickle.loads(row[0]) if row else None
            if not backup.exists():
                with sqlite3.connect(backup) as dest:db.backup(dest)
        with sqlite3.connect(backup) as db:assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        progress=load(target/'original_proposal_progress.json',load(folder/'proposal_progress.json',{}))
        pause=load(BOLT/'task_pauses'/f'{task}.json')
        if not (target/'original_pause.json').exists():atomic(target/'original_pause.json',pause)
        if not (target/'original_proposal_progress.json').exists():atomic(target/'original_proposal_progress.json',progress)
        audits[task]=dict(saved_rows=len(state['rows']),round=number,measurements=before,
            backup=str(backup),backup_sha256=sha(backup),proposal_status=proposal['status'] if proposal else None)
        policies[task]=dict(failed_round=number,failed_proposal={k:progress.get(k) for k in
            ['round','latent_batches','latent_attempts','accepted','rejected','at']},
            pending_batch_already_measured=bool(proposal and proposal['status']=='complete'))
    config=dict(version=1,authorization='User authorized random valid proposals and resumption of remaining BOLT tasks; automatic final Hugging Face results upload',
        scope='Nine remaining tasks only; preserve measured and journaled proposals; latent-first future batches, random valid unique top-up on exhaustion',
        max_random_draws=10000,batch_size=10,total_evaluations_per_task=800,tasks=policies,
        uniqueness='Against all prior observations and current batch',
        feasibility='Strict native codec validation, no cross joins; original SQL timing and censoring',
        decoder_substitution_fallback='Still rejected')
    if POLICY.exists():assert load(POLICY)==config,'Policy already exists with different identity'
    else:atomic(POLICY,config)
    baseline=OUT/'baseline.json'
    if baseline.exists():
        saved=load(baseline)['tasks']
        for task in tasks:
            for field in ['saved_rows','round','measurements','backup_sha256']:
                assert saved[task][field]==audits[task][field]
    else:atomic(baseline,dict(tasks=audits,recipe_sha256=sha(BOLT/'recipe.json'),runner_sha256=sha(BOLT/'run_lolbo.py')))
    placement=load(ROOT/'placement_cpu5.json');results={}
    for task in tasks:
        folder=BOLT/'runs'/task;journal=runner.Journal(folder/'runtime.sqlite',runner.identity(task))
        try:
            assert measurements(journal.db)==audits[task]['measurements']
            state=journal.get('lolbo_state');number=len(state['rounds'])+1
            policy=dict(config['tasks'][task],policy_path=str(POLICY),policy_sha256=sha(POLICY),max_random_draws=config['max_random_draws'])
            old=journal.get(f'proposal/{number}')
            if not old or old['status']!='complete':
                assert not journal.db.execute('SELECT 1 FROM kv WHERE key LIKE ?',(f'measurement/{number}/%',)).fetchone()
                path=folder/f'random_fallback_proposal_{number:03}.pickle'
                if not path.exists():
                    accepted=[];rejected=[];prior=folder/f'proposal_recovery_{number:03}.pickle'
                    if prior.exists():
                        with prior.open('rb') as stream:previous=pickle.load(stream)
                        assert previous['identity']['state_sha256']==fallback.state_digest(state)
                        accepted=previous['accepted'];rejected=previous['rejected']
                    seen={runner.plan_key(r['plan']) for r in state['rows']}
                    for row in accepted:
                        runner.canonicalize(task,row['plan'],strict=True)
                        assert runner.plan_key(row['plan']) not in seen;seen.add(runner.plan_key(row['plan']))
                        row.setdefault('proposal_source','lolbo')
                    checkpoint=dict(identity=dict(task=task,round=number,state_sha256=fallback.state_digest(state),
                        recipe_sha256=sha(BOLT/'recipe.json'),policy_sha256=sha(POLICY)),accepted=accepted,rejected=rejected,
                        next_retry=runner.recipe()['proposal_policy']['max_latent_batches'],
                        fit=dict(train_rows=sum(not r['censored'] for r in state['rows']),epochs=0,
                            seed=runner.seed_for(task,'lolbo',number,runner.recipe()['seed']),
                            prior_failed_proposal=policy['failed_proposal'],retained_latent_count=len(accepted)))
                    fallback.checkpoint_write(path,checkpoint)
                vae=runner.QueryVAEBackend(runner.recipe()['vae_pool'],task,runner.valid_fallback(task,state['rows']),seed=runner.recipe()['seed'])
                vae.pool.endpoints=placement['vae_endpoints'].copy()
                batch=journal.once(f'proposal/{number}',dict(task=task,round=number,batch_size=10),
                    lambda:fallback.next_batch(runner,task,state,vae,number,policy))
            else:batch=old['result']
            assert len(batch['items'])==10
            seen={runner.plan_key(r['plan']) for r in state['rows']}
            for item in batch['items']:
                runner.canonicalize(task,item['plan'],strict=True)
                assert runner.plan_key(item['plan']) not in seen;seen.add(runner.plan_key(item['plan']))
            assert measurements(journal.db)==audits[task]['measurements']
            results[task]=dict(round=number,random_count=batch['fit'].get('random_fallback_count',0),
                rows_preserved=len(state['rows']),measurements_unchanged=True)
            atomic(OUT/'staging_progress.json',dict(tasks=results,sql_calls=0))
            print(json.dumps(dict(task=task,**results[task])),flush=True)
        finally:journal.close()
    atomic(OUT/'staged.json',dict(tasks=results,policy_sha256=sha(POLICY),sql_calls=0))

if __name__=='__main__':main()
