"""Pin existing artifacts and build an immutable, dependency-gated queue entry."""
import sqlite3
from common import *

def main():
    if (ROOT/'recipe.json').exists():raise FileExistsError('Queue already prepared; do not replace it')
    bolt=load(BOLT/'recipe.json');manifest=load(TRANSFER/'corpus/manifest.json')
    train=(SOURCE/'train800.txt').read_text().split();test=(SOURCE/'test200.txt').read_text().split()
    if len(train)!=800 or len(test)!=200 or set(train)&set(test) or set(test)!=set(bolt['tasks']):raise ValueError('Train/test mismatch')
    with sqlite3.connect((TRANSFER/'rgpe/models.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        rows=db.execute('SELECT task,metadata,sha256,length(payload) FROM models').fetchall()
    if len(rows)!=788 or set(r[0] for r in rows)!=set(manifest['source_tasks']):raise ValueError('Incomplete query model bank')
    corpus_sha=sha(TRANSFER/'corpus/manifest.json')
    for task,metadata,digest,_ in rows:
        meta=json.loads(metadata)
        if (not meta['reload_verified'] or meta['corpus_sha256']!=corpus_sha
                or meta['source_payload_sha256']!=manifest['task_hashes'][task]
                or meta['representation']!=manifest['representation'] or task not in train or task in test):
            raise ValueError('Invalid source GP provenance '+task)
    if len(manifest['excluded_tasks'])!=12 or set(manifest['excluded_tasks'])&set(manifest['source_tasks']):raise ValueError('Bad source exclusions')
    pool=load(bolt['pool_path'])['tasks']
    for task in test:
        initial=pool[task]
        if len(initial)!=30 or sum(not r['censored'] for r in initial)<2:raise ValueError('Bad BOLT30 '+task)
    services=load(MIG/'vae_services.json')['services'];tokens=[]
    for item in services:tokens.append(item['command'][item['command'].index('--token-file')+1])
    if len(services)!=16 or len(set(tokens))!=1:raise ValueError('Invalid existing VAE deployment')
    cfg=dict(name=ROOT.name,domain='ceb_query_runtime',method='rgpe_fixed_top80_bootstrap100',
        tasks=bolt['tasks'],train_tasks=train,seed=1,rounds=77,batch_size=10,warm_start_rows=30,
        total_observations=800,new_evaluations=770,plot_rounds=80,
        budget_definition='30 saved initialization evaluations + 77 new batches of 10 = 800 total; initialization is plotted from the beginning',
        initialization_policy='exact_saved_BOLT30_plans_runtimes_order_and_provenance; no redraw or relabeling',
        pool_path=bolt['pool_path'],pool_sha256=bolt['pool_sha256'],timeout_seconds=50,
        n_candidates=1500,screen_size=200,candidate_policy='native_unbounded_LOLBO_Sobol_mask_best_uncensored_center',
        acquisition='target_EI_1500_to_200_then_correlated_RGPE_Thompson_batch10_without_replacement',
        representation=manifest['representation'],vae_sha256=manifest['vae_sha256'],
        vae_pool=str(ROOT/'services/vae_pool.json'),native=str(SOURCE/'native'),
        lower=manifest['lower'],upper=manifest['upper'],model_python=MODEL_PYTHON,
        rgpe_repo='/root/data/cys/baseline/repos/transfer-hpo-framework',
        rgpe_bank=str(TRANSFER/'rgpe/models.sqlite'),rgpe_sources=manifest['source_tasks'],
        rgpe_model_hashes={t:digest for t,_,digest,_ in rows},source_payload_hashes=manifest['task_hashes'],
        corpus_sha256=corpus_sha,
        source_count=788,training_split_size=800,excluded_source_tasks=manifest['excluded_tasks'],
        source_screen_count=80,source_screen_policy='fixed_top80_ordered_pair_ranking_on_initial_uncensored_only',
        rgpe_sampling_mode='bootstrap',rgpe_rank_samples=100,rgpe_weight_dilution='probabilistic-ld',
        dilution_horizon=800,update_e2e=False,recenter=False,
        proposal_policy=dict(max_latent_batches=200,decoder_substitution='reject_and_count_as_rejected_proposal',
            random_fallback=False,strict_validation=True,exclude_crossjoins=True,exclude_duplicates=True),
        reference_campaign=str(REFERENCE),reference_recipe_sha256=sha(REFERENCE/'rgpe/recipe.json'),
        bolt_recipe_sha256=sha(BOLT/'recipe.json'),start_dependency='all_200_BOLT_tasks_complete_and_databases_idle',
        worker_hosts=['LLMOptimizer4','LLMOptimizer5'],worker_capacity=30,vae_host='LLMOptimizer3',vae_replicas=16,
        authorized_by='User requested queuing query RGPE test200 after BOLT',created_at=time.time())
    dependencies=[BOLT/'recipe.json',BOLT/'run_lolbo.py',Path(bolt['pool_path']),
        TRANSFER/'corpus/manifest.json',SOURCE/'train800.txt',SOURCE/'test200.txt',
        SOURCE/'native/vae/CEB_64_author.ckpt',SOURCE/'native/codec/codec.py',
        TOOLS/'query_vae_service.py',TOOLS/'query_vae_client.py',TOOLS/'peptide_transfer_models.py',
        TOOLS/'peptide_transfer.py',TOOLS/'peptide_rgpe_exact.py',TOOLS/'peptide_rgpe_posterior.py',
        TOOLS/'query_fsbo_eval.py',OPS/'fleet.py',HYB/'batch_code/query_data.py',HYB/'batch_code/query_protocol.py',
        HYB/'batch_code/single_method.py',HYB/'batch_code/backends.py',
        REFERENCE/'code/source_screen.py',REFERENCE/'code/screening.py',
        Path(cfg['rgpe_repo'])/'rgpe/methods/rgpe.py',Path(cfg['rgpe_repo'])/'rgpe/utils.py',
        MIG/'placement.json',MIG/'placement_cpu5.json',MIG/'vae_services.json']
    import re
    task_sql={}
    for task in cfg['tasks']:
        match=re.fullmatch(r'CEB_(\d+[A-Z])(\d+)',task)
        path=SOURCE/'native/workload/ceb-3k'/match[1].lower()/((match[1]+match[2]).lower()+'.sql')
        task_sql[task]=sha(path);dependencies.append(path)
    cfg['task_sql_sha256']=task_sql
    dependencies+=list(ROOT.glob('*.py'))
    cfg['pinned_files']={str(path):sha(path) for path in dependencies}
    if sha(SOURCE/'native/vae/CEB_64_author.ckpt')!=cfg['vae_sha256']:raise ValueError('Original VAE changed')
    atomic(ROOT/'services/vae_pool.json',dict(domain='ceb_query_runtime',token_file=tokens[0],
        workers=[dict(url='http://127.0.0.1:%s'%(24300+i)) for i in range(16)],
        expected_checkpoint_sha256=cfg['vae_sha256']))
    atomic(ROOT/'recipe.json',cfg)
    atomic(ROOT/'queue/job.json',dict(status='prepared_waiting_for_validation',campaign=str(ROOT),
        recipe_sha256=sha(ROOT/'recipe.json'),depends_on=str(BOLT),dependency_tasks=200,
        requested_tasks=200,total_evaluations_per_task=800,initialization_evaluations=30,
        new_rounds=77,batch_size=10,source_models=788,source_selection=80,bootstrap_samples=100,
        run_after_bolt_only=True,sql_calls_during_queueing=0,at=time.time()))
    print(json.dumps(dict(prepared=str(ROOT),tasks=200,source_models=788,new_rounds=77,total_evaluations=160000)),flush=True)

if __name__=='__main__':main()
