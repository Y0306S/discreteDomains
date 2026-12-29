"""Four cohorts per domain with audited full-cohort and training promotion barriers."""
import json
from pathlib import Path
import shlex
import subprocess
import time
from common import ROOT,PY,read,sha,atomic,lock,verify_pins

def remote(host,command):
    result=subprocess.run(['ssh','-o','ConnectTimeout=15',host,shlex.join(command)],capture_output=True,text=True,timeout=60)
    if result.returncode:raise RuntimeError(result.stderr+result.stdout)
    return result.stdout

def group_recipe(cfg,domain,group):
    path=ROOT/domain/('group%d'%group)/'recipe.json';spec=cfg['domains'][domain]
    weight=Path(spec['base_weights']) if group==1 else ROOT/domain/('training_after%d'%(group-1))/'weights'
    if group>1:
        training=read(weight.parent/'status.json')
        assert training['status']=='complete' and training['reload_verified'] and training['step']==cfg['meta_steps']
        assert training['weights_sha256']==sha(weight)
    recipe=dict(read(ROOT/domain/'base_recipe.json'),domain=domain,tasks=spec['groups'][group-1],group=group,
        initialization=spec['initialization'],fresh_budget=spec['fresh_budget'],batch_size=spec['batch_size'],
        fsbo_weights=str(weight),fsbo_weights_sha256=sha(weight),vae=spec['vae'],vae_sha256=spec['vae_sha256'],
        lower=spec['lower'],upper=spec['upper'],seed=cfg['seed'],initialization_rescored=False,
        vae_policy='original_author_frozen',e2e_every=0,n_candidates=5000,method='fsbo',
        fsbo_target_epochs=spec['target_max_updates'],target_max_updates=spec['target_max_updates'],
        fsbo_target_learning_rate=.001,fsbo_target_patience=16,gp_initial_epochs=20,gp_update_epochs=2,
        learning_rate=.001,similarity=.75,fsbo_repo='/root/data/cys/baseline/repos/FSBO',
        peptide_cpu=spec['cpu_upstream'],cpu_upstream=spec['cpu_upstream'],
        initialization_policy=cfg.get('query_initialization_policy') if domain=='query' else 'exact_saved_HF_warm250',
        initialization_plans_sha256=sha(ROOT/domain/'initialization.json'),
        budget_definition='50_fixed_random_plans_plus750_proposal_slots_cached_duplicates_charged' if domain=='query' else '250_saved_warm_plus3750_distinct_fresh_including_infeasible_decodes')
    if path.exists():assert read(path)==recipe
    else:atomic(path,recipe)
    return path

def validate_group(cfg,domain,group):
    spec=cfg['domains'][domain];root=ROOT/domain/('group%d'%group);recipepath=root/'recipe.json';validated=[]
    # A task failure quarantines only that task. Continue admitting every
    # healthy task in this cohort, while withholding shared training/promotion.
    failed=[];incomplete=[];completed=[]
    for task in spec['groups'][group-1]:
        directory=root/'runs'/task
        if (directory/'failed.json').exists():failed.append(task)
        elif not (directory/'complete.json').exists():incomplete.append(task)
        else:completed.append(task)
    atomic(root/'barrier.json',dict(domain=domain,group=group,at=time.time(),
        failed_tasks=failed,incomplete_tasks=incomplete,completed_tasks=completed,
        admission_continues=True,
        status='waiting_for_task_recovery' if failed and not incomplete else
            ('evaluating_remaining_tasks' if failed or incomplete else 'validating'),
        training_promotion_allowed=not failed and not incomplete))
    if failed or incomplete:return None
    for task in spec['groups'][group-1]:
        directory=root/'runs'/task;receipt=read(directory/'complete.json')
        assert receipt['identity']['recipe_sha256']==sha(recipepath)
        assert receipt['identity']['vae_sha256']==spec['vae_sha256']
        assert receipt['history_sha256']==sha(directory/'history.json')
        assert receipt['training_sha256']==sha(directory/'training.npz')
        history=read(directory/'history.json');rows=history['observations']
        if domain=='query':assert len(rows)==800 and history['proposals']==750
        else:assert history['fresh_evaluations']==3750 and len({r['sequence'] for r in rows})==4000
        assert not (directory/'oracle_unknown.json').exists()
        validated.append(dict(task=task,history_sha256=receipt['history_sha256'],training_sha256=receipt['training_sha256']))
    audit=dict(domain=domain,group=group,tasks=validated,validated_at=time.time(),passed=True)
    atomic(root/'validated.json',audit);return audit

def main():
    cfg=verify_pins();gate=read(ROOT/'READY.json')
    assert gate['passed'] and gate['config_sha256']==sha(ROOT/'config.json')
    with lock(ROOT/'queue.lock'):
        for domain in cfg['domain_order']:
            for group in range(1,5):
                recipe=group_recipe(cfg,domain,group)
                while True:
                    if (ROOT/'STOP').exists():atomic(ROOT/'state.json',dict(status='stopped',domain=domain,group=group,at=time.time()));return
                    if (ROOT/'PAUSE').exists():time.sleep(5);continue
                    atomic(ROOT/'state.json',dict(status='evaluating',domain=domain,group=group,recipe=str(recipe),at=time.time()))
                    audit=validate_group(cfg,domain,group)
                    if audit:break
                    time.sleep(10)
                if group<4:
                    label=ROOT/domain/('training_after%d'%group);statuspath=label/'status.json'
                    if not statuspath.exists() or read(statuspath).get('status')!='complete':
                        atomic(ROOT/'state.json',dict(status='training',domain=domain,after_group=group,at=time.time()))
                        remote('LLMOptimizer4',[PY,str(ROOT/'code/control.py'),'training','--domain',domain,'--after-group',str(group)])
                        while not statuspath.exists() or read(statuspath).get('status')!='complete':
                            if (ROOT/'STOP').exists():
                                atomic(ROOT/'state.json',dict(status='stopped_training_checkpoint_pending',domain=domain,after_group=group,at=time.time()))
                                return
                            if statuspath.exists() and read(statuspath).get('status')=='failed':raise RuntimeError('Meta-training failed')
                            process=read(ROOT/'processes'/('%s_training%d.json'%(domain,group)))
                            # Check remote ownership at a low rate; a dead trainer
                            # holds the barrier for review rather than promoting stale weights.
                            probe=remote('LLMOptimizer4',['/usr/bin/python3','-c',
                                "from pathlib import Path; p=Path('/proc/%d/stat'); print((lambda v:v[19] if v[0]!='Z' else 'zombie')(p.read_text().rsplit(')',1)[1].split()) if p.exists() else 'absent')"%process['pid']]).strip()
                            if probe!=str(process['start_ticks']):
                                if not statuspath.exists() or read(statuspath).get('status')!='complete':raise RuntimeError('Trainer exited before validation')
                            time.sleep(30)
        atomic(ROOT/'state.json',dict(status='complete',completed=dict(query=200,peptide=200),at=time.time()))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        previous=read(ROOT/'state.json')
        atomic(ROOT/'queue_failure.json',dict(at=time.time(),error=traceback.format_exc(),last_state=previous))
        atomic(ROOT/'state.json',dict(previous,status='held_for_review',at=time.time()))
        raise
