"""Encode the exact saved BOLT30 plans with the source bank's author VAE."""
from concurrent.futures import ThreadPoolExecutor
import sys
from common import *

def main():
    import numpy as np
    cfg=verify_files();verify_bolt_completion(cfg)
    sys.path.insert(0,str(TOOLS));sys.path.insert(0,str(HYB/'batch_code'))
    from query_vae_client import QueryVAEPool
    from query_data import canonicalize,plan_key
    pool=load(cfg['pool_path'])['tasks'];vae=QueryVAEPool(cfg['vae_pool'],timeout=1800)
    for health in vae.health():
        if health.get('checkpoint_sha256')!=cfg['vae_sha256']:raise ValueError('Wrong query VAE')
    def one(task):
        rows=pool[task]
        if len(rows)!=30 or len({plan_key(r['plan']) for r in rows})!=30:raise ValueError('Invalid BOLT30 '+task)
        for row in rows:canonicalize(task,row['plan'],strict=True)
        path=ROOT/'initialization'/(task+'.npz');meta=path.with_suffix('.json')
        if path.exists():
            record=load(meta,{})
            if record.get('recipe_sha256')!=sha(ROOT/'recipe.json') or record.get('sha256')!=sha(path):
                raise ValueError('Initialization checkpoint changed '+task)
            return
        z=np.asarray(vae.encode_mean([r['plan'] for r in rows],task=task),dtype=np.float32)
        if z.shape!=(30,64) or not np.isfinite(z).all():raise ValueError('Invalid query encodings')
        runtime=np.asarray([r['runtime'] for r in rows],dtype=np.float64)
        usable=np.asarray([not r['censored'] for r in rows],dtype=bool)
        if usable.sum()<2:raise ValueError('Too few uncensored initial points '+task)
        low,high=np.asarray(cfg['lower']),np.asarray(cfg['upper'])
        x=((z-low)/np.where(high>low,high-low,1.)).astype(np.float32)
        path.parent.mkdir(exist_ok=True);temp=path.with_name(path.name+'.tmp.npz')
        np.savez(str(temp),z=z,x=x,runtime=runtime,usable=usable);temp.replace(path)
        atomic(meta,dict(task=task,rows=30,uncensored=int(usable.sum()),sha256=sha(path),
            recipe_sha256=sha(ROOT/'recipe.json'),pool_sha256=cfg['pool_sha256'],
            vae_sha256=cfg['vae_sha256'],sql_calls=0))
    with ThreadPoolExecutor(max_workers=8) as executor:list(executor.map(one,cfg['tasks']))
    atomic(ROOT/'initialization/complete.json',dict(tasks=200,rows=6000,sql_calls=0,
        recipe_sha256=sha(ROOT/'recipe.json'),at=time.time()))

if __name__=='__main__':main()
