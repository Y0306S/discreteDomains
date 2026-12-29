"""RGPE acquisition with the existing durable BOLT SQL observation state machine."""
import argparse
import copy
import pickle
import sys
from common import *

def candidate_pool(center,length,count):
    import torch
    # Native unbounded LOLBO Sobol box and approximately 20 perturbed coordinates.
    dim=len(center);low=center-8.*length/2.;high=center+8.*length/2.
    perturb=torch.quasirandom.SobolEngine(dim,scramble=True).draw(count).to(center)
    perturb=low+(high-low)*perturb
    mask=torch.rand(count,dim,dtype=center.dtype)<=min(20./dim,1.)
    empty=torch.where(mask.sum(dim=1)==0)[0]
    if len(empty):mask[empty,torch.randint(0,max(dim-1,1),(len(empty),))]=True
    result=center.expand(count,dim).clone();result[mask]=perturb[mask]
    return result

class ModelClient:
    def __init__(self,task,cfg):
        sys.path.insert(0,str(TOOLS))
        from peptide_transfer_models import receive,send
        self.receive,self.send,self.last_sample=receive,send,None
        self.child=subprocess.Popen([cfg['model_python'],'-u',str(ROOT/'model.py'),task],
            env=environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def request(self,op,**values):
        self.send(self.child.stdin,dict(values,op=op));reply=self.receive(self.child.stdout)
        if reply is None or reply.get('error'):raise RuntimeError('Query RGPE: '+str(reply))
        return reply['result']
    def close(self):
        try:
            if self.child.poll() is None:self.send(self.child.stdin,dict(op='close'))
        except (BrokenPipeError,OSError):pass
        finally:
            self.child.stdin.close();self.child.stdout.close()
            try:self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:self.child.terminate();self.child.wait(timeout=10)

def initial(runner,task,rows,vae):
    import numpy as np
    path=ROOT/'initialization'/(task+'.npz');meta=load(path.with_suffix('.json'),{})
    if meta.get('recipe_sha256')!=sha(ROOT/'recipe.json') or meta.get('sha256')!=sha(path):raise ValueError('Initial encoding changed')
    with np.load(str(path)) as data:z=data['z'].copy();runtime=data['runtime'].copy()
    if len(rows)!=recipe()['warm_start_rows'] or not np.array_equal(runtime,[r['runtime'] for r in rows]):raise ValueError('Initial runtime mismatch')
    rows=copy.deepcopy(rows)
    for row,vector in zip(rows,z.tolist()):row['z']=vector
    return dict(rows=rows,rounds=[],turbo=vars(runner.lolbo.TurboState(dim=64,batch_size=10,
        best_value=max(-r['runtime'] for r in rows if not r['censored']))))

def next_batch(runner,client,task,state,vae,number,cfg):
    from rgpe_random_fallback import resume, fill, policy
    cached = resume(runner, task, state, vae, number, cfg)
    if cached is not None:return cached
    import numpy as np
    import torch
    from botorch.generation import MaxPosteriorSampling
    from query_fsbo_eval import BridgeModel,normalized
    class AcquisitionBridge(BridgeModel):
        def posterior(self,x,observation_noise=False,posterior_transform=None,**kwargs):
            if posterior_transform is not None:raise ValueError('Unexpected acquisition posterior transform')
            return super().posterior(x,observation_noise=observation_noise)
    from oracle.oracle import plan_has_crossjoin
    from workload.workloads import WorkloadSpec,OracleCodec
    observed=[];keys=set()
    for row in state['rows']:
        key=runner.plan_key(row['plan'])
        if not row['censored'] and key not in keys:
            observed.append(row);keys.add(key)
    count=min(cfg['batch_size'],cfg['total_observations']-len(state['rows']))
    seed=runner.seed_for(task,'rgpe_top80_bootstrap100',number,cfg['seed'])
    features=np.asarray([r['z'] for r in observed],dtype=np.float32)
    scores=np.asarray([-r['runtime'] for r in observed],dtype=np.float64)
    cold=len(observed)<2
    fit=(dict(method='cold_start_feasible_Sobol',target_observations=len(observed),
        reason='need_two_unique_uncensored_points_for_RGPE_ranking') if cold else
        client.request('fit',x=normalized(features,cfg),score=scores,seed=seed%(2**31-1)))
    center=torch.tensor(features[int(np.argmax(scores))],dtype=torch.float32)
    seen={runner.plan_key(r['plan']) for r in state['rows']};accepted=[];rejected=[];telemetry=[]
    definition,_,_,_=runner.definition(task);spec=WorkloadSpec.from_definition(definition,OracleCodec.Aliases)
    for retry in range(cfg['proposal_policy']['max_latent_batches']):
        torch.manual_seed((seed+retry)%(2**63-1))
        candidates=candidate_pool(center,state['turbo']['length'],cfg['n_candidates'])
        if cold:
            z=candidates[:count-len(accepted)]
            screen=dict(info=dict(method='cold_start_feasible_Sobol'))
        else:
            screen=client.request('screen',candidates=normalized(candidates.numpy(),cfg),best_runtime=float(-scores.max()))
            indices=np.asarray(screen['indices'])
            if (indices.shape!=(200,) or len(set(indices.tolist()))!=200 or indices.min()<0 or indices.max()>=len(candidates)):
                raise ValueError('Invalid target-EI shortlist')
            with torch.no_grad():
                z=MaxPosteriorSampling(model=AcquisitionBridge(client,cfg),replacement=False)(
                    candidates[torch.as_tensor(indices,dtype=torch.long)],num_samples=count-len(accepted))
        decoded=vae.decode(z.tolist(),seed=(seed+retry)%(2**31-1))
        if len(decoded)!=len(z):raise ValueError('Decoder batch length changed')
        for latent,item in zip(z.tolist(),decoded):
            try:
                if item.get('fallback'):raise ValueError('decoder_substitution_fallback')
                plan=runner.canonicalize(task,item['plan']);runner.canonicalize(task,plan,strict=True)
                key=runner.plan_key(plan)
                if key in seen:raise ValueError('duplicate')
                if plan_has_crossjoin(spec,list(plan)):raise ValueError('cross_join')
            except (ValueError,TypeError,KeyError,IndexError) as exc:
                rejected.append(dict(retry=retry,error=str(exc),decoded=item));continue
            accepted.append(dict(plan=plan,proposed_z=latent,raw_vae_tokens=item['plan'],
                decode_retries=item.get('decode_retries'),native_canonicalized=item['plan']!=plan,
                proposal_source='rgpe_top80_bootstrap100'));seen.add(key)
        telemetry.append(dict(retry=retry,screen=screen['info'],posterior=client.last_sample))
        runner.atomic(ROOT/'runs'/task/'proposal_progress.json',dict(task=task,round=number,
            latent_batches=retry+1,accepted=len(accepted),rejected=len(rejected),at=time.time()))
        if len(accepted)==count:
            return dict(items=accepted,rejected=rejected,fit=dict(fit,acquisition=telemetry,
                proposal_policy_sha256=policy()['policy_sha256']))
    return fill(runner,task,state,vae,number,cfg,accepted,rejected,fit,telemetry)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('task');parser.add_argument('--max-rounds',type=int);args=parser.parse_args()
    cfg=verify_files()
    if not load(ROOT/'prefilter/complete.json',{}).get('tasks')==len(cfg['tasks']):raise RuntimeError('Source screening not ready')
    sys.path[:0]=[str(ROOT),str(TOOLS)]
    import runner
    runner.ROOT=ROOT
    runner.identity=lambda task:dict(recipe_sha256=sha(ROOT/'recipe.json'),task=task,
        pool_sha256=cfg['pool_sha256'],vae_sha256=cfg['vae_sha256'],corpus_sha256=cfg['corpus_sha256'],
        method='query_rgpe_fixed_top80_bootstrap100',rounds=cfg['rounds'],batch_size=cfg['batch_size'],initialization_rows=cfg['warm_start_rows'])
    runner.make_initial=lambda task,rows,vae:initial(runner,task,rows,vae)
    original_observed=runner.observed
    from rgpe_random_fallback import annotate_observation
    runner.observed=lambda plan,result,index,source:annotate_observation(runner,args.task,
        original_observed(plan,result,index,'rgpe_top80_bootstrap100'))
    client=ModelClient(args.task,cfg)
    runner.next_batch=lambda task,state,vae,number:next_batch(runner,client,task,state,vae,number,cfg)
    try:runner.run_task(args.task,max_rounds=args.max_rounds)
    finally:client.close()

if __name__=='__main__':main()
