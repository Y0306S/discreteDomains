"""64-D query adaptation of the peptide top80/bootstrap100 RGPE backend."""
import argparse
import pickle
import sys
from types import SimpleNamespace
from common import *

class Backend:
    def __init__(self,cfg,task):
        import numpy as np
        sys.path[:0]=[str(REFERENCE/'code'),str(TOOLS),cfg['rgpe_repo']]
        from peptide_transfer_models import SourceBank
        from source_screen import MeanSource
        self.cfg,self.task,self.ensemble=cfg,task,None
        path=ROOT/'prefilter'/task/'selection.json';selection=load(path)
        initial_path=ROOT/'initialization'/(task+'.npz')
        if (selection['recipe_sha256']!=sha(ROOT/'recipe.json') or
                selection['initialization_sha256']!=sha(initial_path)):
            raise ValueError('Fixed source screen identity changed')
        with np.load(str(initial_path)) as data:
            self.initial_x=data['x'][data['usable']].copy()
            self.initial_y=data['runtime'][data['usable']].copy()
        tasks=selection['selected_tasks']
        if len(tasks)!=80 or len(set(tasks))!=80 or not set(tasks)<=set(cfg['rgpe_sources']):raise ValueError('Wrong top80 inventory')
        self.bank=SourceBank(dict(cfg,rgpe_sources=tasks));self.means=[]
        for name in tasks:
            path=ROOT/'prefilter/mean_models'/(name+'.pkl')
            if sha(path)!=selection['light_model_hashes'][name]:raise ValueError('Mean model changed')
            with path.open('rb') as stream:value=pickle.load(stream)
            if value['task']!=name or value['model_sha256']!=cfg['rgpe_model_hashes'][name]:raise ValueError('Mean provenance mismatch')
            self.means.append(MeanSource(value))
        self.selection_sha256=sha(ROOT/'prefilter'/task/'selection.json')

    def fit(self,x,score,seed):
        import numpy as np
        from ConfigSpace import ConfigurationSpace,UniformFloatHyperparameter
        from smac.epm.util_funcs import get_types
        from rgpe.utils import get_gaussian_process
        from rgpe.methods.rgpe import compute_rank_weights
        from peptide_rgpe_exact import exact_objective
        x,score=np.asarray(x),np.asarray(score).reshape(-1);y=-score
        n=len(self.initial_y)
        if (x.shape!=(len(y),64) or len(y)<n or not np.isfinite(x).all() or not np.isfinite(y).all()
                or not np.array_equal(x[:n],self.initial_x) or not np.array_equal(y[:n],self.initial_y)):
            raise ValueError('Invalid query targets or initialization prefix')
        rng=np.random.RandomState(seed);cs=ConfigurationSpace()
        cs.add_hyperparameters([UniformFloatHyperparameter('z%03d'%i,0.,1.) for i in range(64)])
        types,bounds=get_types(cs,None);self.bank.target=None;started=time.monotonic()
        target=get_gaussian_process(cs,types,bounds,rng,None)
        with exact_objective(target):target.train(x.astype(np.float64),y)
        fit_seconds=time.monotonic()-started;mean,scale=float(y.mean()),float(y.std()) or 1.
        weights,drop=compute_rank_weights(x,(y-mean)/scale,self.means,target,100,'bootstrap',
            'probabilistic-ld',800,rng)
        if weights.shape!=(81,) or not np.isfinite(weights).all() or not np.isclose(weights.sum(),1.):raise ValueError('Invalid RGPE weights')
        self.bank.target=target
        self.ensemble=SimpleNamespace(model_list_=self.bank,weights_=weights,Y_mean_=mean,Y_std_=scale,variance_mode='average')
        return dict(method='rgpe_top80_bootstrap100',target_observations=len(y),source_models=80,
            source_tasks=self.bank.tasks,weights=weights.tolist(),drop_probabilities=list(drop),
            target_weight=float(weights[-1]),sampling_mode='bootstrap',bootstrap_samples=100,
            dilution_horizon=800,source_selection_sha256=self.selection_sha256,
            target_fit_seconds=fit_seconds,seconds=time.monotonic()-started,seed=seed)

    def screen(self,candidates,best_runtime):
        from screening import shortlist
        value=shortlist(self.bank.target,candidates,best_runtime,self.ensemble.Y_mean_,self.ensemble.Y_std_,200)
        value['info']['direction']='minimize_query_runtime_seconds'
        return value

    def sample(self,candidates,count,seed):
        from peptide_rgpe_posterior import merge_posterior,sample_posterior
        mean,covariance,info=merge_posterior(self.ensemble,candidates,source_output='standardized')
        draws,sampling=sample_posterior(mean,covariance,count,seed)
        info.update(sampling,method='rgpe',higher_is_better=True,score_direction='negative_runtime_seconds')
        return dict(draws=draws,info=info)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('task');args=parser.parse_args()
    cfg=verify_files();sys.path.insert(0,str(TOOLS))
    from peptide_transfer_models import receive,send
    wire=sys.stdout.buffer;sys.stdout=sys.stderr
    backend=Backend(cfg,args.task)
    while True:
        req=receive(sys.stdin.buffer)
        if req is None or req['op']=='close':break
        try:
            op=req.pop('op')
            if op not in ('fit','screen','sample'):raise ValueError('Unknown RGPE operation')
            send(wire,dict(result=getattr(backend,op)(**req)))
        except Exception as exc:send(wire,dict(error=type(exc).__name__+': '+str(exc)))

if __name__=='__main__':main()
