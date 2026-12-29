"""Prepare immutable cohort order, exact saved starts and source model identities."""
import json
from pathlib import Path
import random
import shutil
from common import ROOT, TOOLS, read, sha, atomic

def main():
    if (ROOT/'config.json').exists(): raise FileExistsError('Campaign already prepared')
    native=Path('/root/data/cys/logs/query_train800_author_fixed_20261004/native')
    peptide=Path('/root/data/cys/baseline/campaigns/peptide_bolt_warm250_test200_total4000_20261207')
    qb=Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202')
    bases={'query':Path('/root/data/logs/query_fsbo_test200_20261106_v2/recipe.json'),
           'peptide':Path('/root/data/logs/peptide_transfer_test200_20261028_v1/fsbo/recipe.json')}
    cfg=dict(format='fsbo-continual50-v1', seed=123, domain_order=['query','peptide'],
        group_size=50, meta_steps=100000, meta_batch_size=50, meta_learning_rate=.001,
        training='continue_previous_shared_FSBO_with_original_source_replay_and_cumulative_completed_groups',
        validation='fixed_original_training_side_validation_only',
        vae_policy='original_author_checkpoints_frozen',
        hosts={
          'LLMOptimizer4':dict(hostname='cs-fa498-8793f-server',quota=64,groups=[list(range(i,64,8)) for i in range(8)],reserve_gib=16),
          'LLMOptimizer5':dict(hostname='cs-123f1-07363-server',quota=64,groups=[list(range(i,64,8)) for i in range(8)],reserve_gib=16),
          'Controller':dict(hostname='cs-94bac-0693e-server',quota=32,groups=[list(range(i,32,2)) for i in [2,3]],support=[0,1],reserve_gib=8,worker_growth_gib=5),
          'LLMOptimizer3':dict(hostname='cs-0b2cd-18deb-server',quota=28,groups=[list(range(i,28,2)) for i in [4,5]],support=[0,1,2,3],reserve_gib=12)},domains={},pins={})
    # Two 15-core controller groups and two 12-core GPU-host groups.
    for domain,path in bases.items():
        base=read(path)
        source=Path('/root/data/logs/query_transfer_train800_20261106_v1' if domain=='query' else '/root/data/logs/peptide_transfer_train800_20261027_v2')
        manifest=read(source/'corpus/manifest.json')
        vae=str(native/'vae/CEB_64_author.ckpt') if domain=='query' else read(peptide/'recipe.json')['vae']
        assert sha(vae)==manifest['vae_sha256']
        tasks=list(read(qb/'recipe.json')['tasks'] if domain=='query' else read(peptide/'recipe.json')['allowed_tasks'])
        random.Random(123).shuffle(tasks); assert len(set(tasks))==200
        pools={}
        if domain=='query':
            for task in tasks:
                p=qb/'runs'/task/'complete.json';h=read(p)
                assert h['status']=='complete' and h['warm_observations']==50
                rows=h['rows'][:50]
                assert len({tuple(r['plan']) for r in rows})==50
                pools[task]=dict(rows=[dict(plan=r['plan'],score=-float(r['runtime']),runtime=float(r['runtime']),
                    censored=bool(r['censored']),feasible=not r['censored'],phase='initialization',cached=True,
                    provenance=r.get('provenance'),z=r['z']) for r in rows],source=str(p),source_sha256=sha(p))
        else:
            original=read(peptide/'initialization.json')
            for task in tasks:
                p=original[task];assert len(set(p['sequences']))==250
                pools[task]=dict(reference=p['reference'],rows=[dict(sequence=x,score=float(y),mic=-float(y),
                    feasible=True,censored=False,phase='initialization',cached=True,provenance=provenance)
                    for x,y,provenance in zip(p['sequences'],p['scores'],p['sources'])])
        directory=ROOT/domain; directory.mkdir(parents=True,exist_ok=True)
        atomic(directory/'initialization.json',pools)
        atomic(directory/'base_recipe.json',base)
        cfg['domains'][domain]=dict(groups=[tasks[i:i+50] for i in range(0,200,50)],vae=vae,vae_sha256=sha(vae),
            corpus=str(source/'corpus'),base_weights=base['fsbo_weights'],base_weights_sha256=sha(base['fsbo_weights']),
            initialization=50 if domain=='query' else 250,fresh_budget=750 if domain=='query' else 3750,
            batch_size=10 if domain=='query' else 50,dimension=64 if domain=='query' else 256,
            target_max_updates=base.get('target_max_updates',base.get('fsbo_target_epochs',1000)),
            lower=manifest['lower'],upper=manifest['upper'],native=str(native),cpu_upstream=base['peptide_cpu'] if domain=='query' else base['cpu_upstream'])
        for p in [directory/'initialization.json',directory/'base_recipe.json',source/'corpus/manifest.json',Path(vae),Path(base['fsbo_weights'])]:cfg['pins'][str(p)]=sha(p)
    for p in (ROOT/'code').glob('*.py'):cfg['pins'][str(p)]=sha(p)
    for name in ['fsbo_target_refit.py','query_fsbo_model.py','peptide_transfer_models.py','query_fsbo_eval.py','peptide_transfer_eval.py','query_vae_client.py','peptide_transfer.py','peptide_test200.py','peptide_tpe_rpc.py','peptide_transfer_policy.py']:
        p=Path(TOOLS)/name;cfg['pins'][str(p)]=sha(p)
    for name in ['fsbo_modules.py','fsbo_utils.py']:
        p=Path('/root/data/cys/baseline/repos/FSBO')/name;cfg['pins'][str(p)]=sha(p)
    for domain,spec in cfg['domains'].items():
        for p in (Path(spec['cpu_upstream'])/'lolbo/utils').rglob('*.py'):cfg['pins'][str(p)]=sha(p)
    atomic(ROOT/'config.json',cfg)
    atomic(ROOT/'state.json',dict(status='prepared',launched=False))
    print(json.dumps(dict(prepared=str(ROOT),query_tasks=200,peptide_tasks=200,optimizer_cores=182,total_quota=188)))

if __name__=='__main__':main()
