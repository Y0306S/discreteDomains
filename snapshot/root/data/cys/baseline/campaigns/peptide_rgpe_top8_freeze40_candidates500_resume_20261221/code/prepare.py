"""Fork stopped legacy checkpoints; never mutate original observations or budget."""
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.with_name('peptide_rgpe_top80_bootstrap100_test200_after_bolt_20261203')
sys.path[:0]=['/root/data/cys/llmoptimizer_benchmark/tools',str(ROOT/'code')]
from runtime import atomic,load
import peptide_local_bo as runner

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    if (ROOT/'evidence/migration.json').exists():
        print('Already prepared; no migration repeated');return
    assert (OLD/'STOP').exists()
    recipe=load(OLD/'rgpe/recipe.json')
    sys.path.insert(0,recipe['cpu_upstream'])
    completed=sorted(p.stem.replace('.tar','') for p in (OLD/'rgpe/runs').glob('*.tar.gz'))
    sources=list((OLD/'rgpe/runs').glob('*/runtime.sqlite'))
    # Audit every source before creating any forked identities.
    for path in sources:
        with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
            assert runner.storage.get(db,'pending') is None, 'Pending oracle work: '+str(path)
            state=runner.storage.get(db,'state')
            assert state['identity']['recipe_sha256']==sha(OLD/'rgpe/recipe.json')
            runner.protocol.check_accounting(recipe,state['progress'],state['rows'])
    recipe.update(n_candidates=500,screen_size=100,source_screen_count=8,
        freeze_after_round=40,freeze_scope='all_objective_and_constraint_GPs_and_ensemble_weights',
        frozen_observation_policy='round40_fit_uses_rows_with_round_less_than_40',
        local_variant='rgpe-resume-top8-bootstrap100-freeze40-screen500-EI100-TS50',
        campaign_variant='legacy_top80_prefix_then_top8_freeze40',
        continuation_parent=str(OLD),continuation_parent_sha256=sha(OLD/'rgpe/recipe.json'),
        legacy_completed_tasks=completed,prepared_at=time.time(),
        legacy_target_reconstruction='one_time_round40_prefix_fit_if_no_target_snapshot')
    recipe['code']=dict(recipe['code'])
    for p in (ROOT/'code').glob('*.py'):recipe['code'][str(p)]=sha(p)
    atomic(ROOT/'rgpe/recipe.json',recipe)
    new_hash=sha(ROOT/'rgpe/recipe.json')
    inventory=recipe['rgpe_sources']
    # Reuse full ranking evidence; select the best8 from the original800, with
    # inventory-order tie breaking. No future or held-out outcomes are consulted.
    for folder in (OLD/'prefilter').glob('pep_*'):
        if not (folder/'initialization.npz').exists():continue
        target=ROOT/'prefilter'/folder.name;target.mkdir(exist_ok=True)
        for name in ('initialization.npz','source_predictions.npz'):
            if (folder/name).exists():shutil.copy2(folder/name,target/name)
        if not (folder/'selection.json').exists():continue
        selection=load(folder/'selection.json')
        ranked=sorted(selection['sources'],key=lambda d:(d['loss'],inventory.index(d['task'])))[:8]
        chosen={d['task'] for d in ranked}
        selection.update(format='rgpe-initial-top8-v1',retained_sources=8,
            recipe_sha256=new_hash,selected_tasks=[t for t in inventory if t in chosen],
            ranked_selected_tasks=[d['task'] for d in ranked],
            light_model_hashes={t:selection['light_model_hashes'][t] for t in chosen},
            original_selection_sha256=sha(folder/'selection.json'))
        for d in selection['sources']:d['selected']=d['task'] in chosen
        atomic(target/'selection.json',selection)
    migrations=[]
    for path in sources:
        task=path.parent.name;destination=ROOT/'rgpe/runs'/task
        destination.mkdir(exist_ok=True)
        with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as original:
            with sqlite3.connect(str(destination/'runtime.sqlite')) as db:original.backup(db)
        db=runner.storage.connect(destination/'runtime.sqlite')
        state=runner.storage.get(db,'state')
        old_identity=copy.deepcopy(state['identity'])
        rows_hash=hashlib.sha256(pickle.dumps(state['rows'],protocol=4)).hexdigest()
        state['identity']=dict(state['identity'],recipe_sha256=new_hash)
        state['continuation']=dict(parent_identity=old_identity,source_state_sha256=sha(path),
            inherited_rounds=state['progress']['rounds'],inherited_rows=len(state['rows']),
            inherited_rows_sha256=rows_hash,migrated_at=time.time())
        assert hashlib.sha256(pickle.dumps(state['rows'],protocol=4)).hexdigest()==rows_hash
        runner.persist(db,destination,state,recipe);db.close()
        migrations.append(dict(task=task,rows_sha256=rows_hash,rows=len(state['rows']),
            source_sha256=sha(path),progress=state['progress']))
    remaining=[t for t in recipe['allowed_tasks'] if t not in completed]
    # Finish saved checkpoints first, then untouched tasks. All200 remain in
    # the aggregate inventory; original6 completions retain their old identity.
    inherited={d['task'] for d in migrations}
    remaining.sort(key=lambda t:t not in inherited)
    hosts={}
    for i,(name,hostname,cores,workers) in enumerate([
        ('Controller','cs-94bac-0693e-server',30,6),
        ('LLMOptimizer4','cs-fa498-8793f-server',64,16),
        ('LLMOptimizer5','cs-123f1-07363-server',64,16)]):
        tasks=[t for j,t in enumerate(remaining) if j%38 in
            (range(0,6) if i==0 else range(6,22) if i==1 else range(22,38))]
        hosts[name]=dict(hostname=hostname,max_workers=workers,partition=i,
            cpu_budget=cores,cpu_ids=list(range(2,32)) if i==0 else list(range(64)),
            tasks=tasks,forward_offset=0,reserve_memory_gib=8 if i==0 else 16)
    assigned=[t for spec in hosts.values() for t in spec['tasks']]
    assert len(assigned)==len(set(assigned))==194 and set(assigned)==set(remaining)
    atomic(ROOT/'queue/plan.json',dict(hosts=hosts,math_ports=[22940,22941,22942,22943],
        vae_ports=list(range(22960,22968)),forward_offset=0,per_worker_growth_gib=6,
        reserve_memory_gib=16,legacy_completed_tasks=completed,
        budget=recipe['comparison_budget'],cpu_allocation=158))
    import secrets
    (ROOT/'services/token').write_text(secrets.token_hex(32)+'\n')
    os.chmod(ROOT/'services/token',0o600)
    atomic(ROOT/'evidence/migration.json',dict(passed=True,parent=str(OLD),at=time.time(),
        recipe_sha256=new_hash,partial_tasks=migrations,legacy_completed=[dict(task=t,
            path=str(OLD/'rgpe/runs'/(t+'.tar.gz')),sha256=sha(OLD/'rgpe/runs'/(t+'.tar.gz')))
            for t in completed],untouched_tasks=len(remaining)-len(migrations),
        pending_requests=0,original_checkpoints_unchanged=True))
    # Include every original dependency, plus this isolated variant and recipe.
    pins=load(OLD/'pins.json')
    for p in (ROOT/'code').glob('*.py'):pins[str(p)]=sha(p)
    pins[str(ROOT/'rgpe/recipe.json')]=new_hash
    atomic(ROOT/'pins.json',pins)
    print(json.dumps(dict(migrated=len(migrations),legacy_complete=len(completed),
        queued=len(remaining),new=len(remaining)-len(migrations))),flush=True)

if __name__=='__main__':main()
