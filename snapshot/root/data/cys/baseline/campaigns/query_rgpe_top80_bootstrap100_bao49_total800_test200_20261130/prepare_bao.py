"""Import exact original Bao observations; encode executed canonical plans."""
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
from common import *


def main():
    import numpy as np
    cfg=recipe()
    sys.path[:0]=[str(HYB/'batch_code'),str(TOOLS)]
    from query_data import canonicalize,plan_key
    from query_vae_client import QueryVAEPool
    source=SOURCE/'native/initialization_data/ceb_3k_bao_initialization.csv'
    pool={task:[] for task in cfg['tasks']}
    with source.open(newline='') as stream:
        for raw in csv.DictReader(stream):
            task=raw['query_name']
            if task not in pool:continue
            original=[int(v) for v in raw['encoded_plan'].split(',')]
            plan=canonicalize(task,original)
            canonicalize(task,plan,strict=True)
            runtime=float(raw['runtime_secs'])
            flag=raw['timed_out'].lower()
            if flag not in ['0','1','true','false'] or not np.isfinite(runtime) or runtime<=0:
                raise ValueError('Invalid original Bao observation')
            censored=flag in ['1','true']
            index=len(pool[task])
            pool[task].append(dict(plan=plan,raw_bao_plan=original,runtime=runtime,censored=censored,
                observation_index=index,plan_id=raw['plan_id'],source_phase='bao_import',
                first_occurrence=True,feasible=not censored,measurement=dict(status='bao_import',
                    original_runtime=runtime,original_censored=censored,sql_calls=0)))
    for task,rows in pool.items():
        if len(rows)!=49 or len({r['plan_id'] for r in rows})!=49:
            raise ValueError('Incorrect Bao49 '+task)
    atomic(Path(cfg['pool_path']),dict(tasks=pool,source=str(source),source_sha256=sha(source),
        initialization_policy=cfg['initialization_policy'],sql_calls=0))
    cfg.update(pool_sha256=sha(cfg['pool_path']),bao_sha256=sha(source))
    # Freeze all implementation and original-source dependencies before encoding.
    files=list(ROOT.glob('*.py'))+[source,Path(cfg['pool_path']),ROOT/'services/vae_pool.json',
        TOOLS/'query_vae_client.py',TOOLS/'peptide_transfer_models.py',
        TOOLS/'peptide_rgpe_posterior.py',TOOLS/'peptide_rgpe_exact.py',
        REFERENCE/'code/source_screen.py',REFERENCE/'code/screening.py',
        Path(cfg['rgpe_repo'])/'rgpe/methods/rgpe.py',Path(cfg['rgpe_repo'])/'rgpe/utils.py',
        HYB/'batch_code/single_method.py',HYB/'batch_code/query_data.py',
        HYB/'batch_code/query_resource_recovery.py',HYB/'batch_code/backends.py']
    cfg['pinned_files']={str(f):sha(f) for f in files}
    atomic(ROOT/'recipe.json',cfg)
    vae=QueryVAEPool(cfg['vae_pool'],timeout=600)
    for h in vae.health():
        if h.get('checkpoint_sha256')!=cfg['vae_sha256']:raise ValueError('VAE checkpoint mismatch')
    def one(task):
        rows=pool[task];path=ROOT/'initialization'/(task+'.npz')
        z=np.asarray(vae.encode_mean([r['plan'] for r in rows],task=task),dtype=np.float32)
        if z.shape!=(49,64) or not np.isfinite(z).all():raise ValueError('Invalid VAE encodings')
        usable=[];seen=set()
        for row in rows:
            key=plan_key(row['plan']);ok=not row['censored'] and key not in seen
            usable.append(ok)
            if ok:seen.add(key)
        if sum(usable)<1:raise ValueError('No uncensored Bao point '+task)
        low,high=np.asarray(cfg['lower']),np.asarray(cfg['upper'])
        x=((z-low)/np.where(high>low,high-low,1.)).astype(np.float32)
        temporary=path.with_suffix('.tmp.npz')
        np.savez(str(temporary),z=z,x=x,runtime=np.asarray([r['runtime'] for r in rows]),usable=usable)
        temporary.replace(path)
        atomic(path.with_suffix('.json'),dict(task=task,rows=49,uncensored_unique=sum(usable),
            sha256=sha(path),recipe_sha256=sha(ROOT/'recipe.json'),pool_sha256=cfg['pool_sha256'],
            vae_sha256=cfg['vae_sha256'],cold_start_required=sum(usable)<2,sql_calls=0))
    with ThreadPoolExecutor(max_workers=8) as executor:list(executor.map(one,cfg['tasks']))
    atomic(ROOT/'initialization/complete.json',dict(tasks=len(cfg['tasks']),rows=49*len(cfg['tasks']),
        sql_calls=0,recipe_sha256=sha(ROOT/'recipe.json'),at=time.time()))
    print('BAO INITIALIZATION COMPLETE',len(cfg['tasks']),flush=True)


if __name__=='__main__':main()
