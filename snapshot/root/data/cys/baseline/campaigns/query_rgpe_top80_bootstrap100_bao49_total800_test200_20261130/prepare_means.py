"""Export mean-only query sources and benchmark weighting on training data."""
import copy
import pickle
import sqlite3
import sys
from common import *


def main():
    import numpy as np
    cfg=recipe()
    sys.path[:0]=[str(TOOLS),str(REFERENCE/'code'),cfg['rgpe_repo']]
    from peptide_transfer_models import SourceBank
    from source_screen import MeanSource,select_indices
    import query_transfer
    import peptide_transfer
    from ConfigSpace import ConfigurationSpace,UniformFloatHyperparameter
    from smac.epm.util_funcs import get_types
    from rgpe.utils import get_gaussian_process
    from rgpe.methods.rgpe import compute_rank_weights
    from peptide_rgpe_exact import exact_objective
    from peptide_rgpe_posterior import merge_posterior,sample_posterior
    from types import SimpleNamespace
    with sqlite3.connect((TRANSFER/'corpus/corpus.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        task=db.execute('SELECT id FROM tasks ORDER BY observations DESC LIMIT 1').fetchone()[0]
        data=query_transfer.read_task(db,task)
    x=peptide_transfer.normalize(data['X'][:100],cfg).astype(np.float32)
    y=data['y'][:100]
    bank=SourceBank(cfg);means=[];names=[];predictions=[];hashes={};parity=[]
    folder=ROOT/'prefilter/mean_models';folder.mkdir(exist_ok=True)
    started=time.monotonic()
    for i,name in enumerate(bank.tasks):
        source=bank[i];gp=source.gp
        state=dict(train=gp.X_train_,alpha=gp.alpha_,kernel=gp.kernel_,
            scale=float(source.std_y_),offset=float(source.mean_y_),task=name,
            model_sha256=cfg['rgpe_model_hashes'][name])
        path=folder/(name+'.pkl')
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as f:pickle.dump(state,f,protocol=4)
        temporary.replace(path);hashes[name]=sha(path)
        compact=MeanSource(state)
        if i<3:
            predicted=compact.predict(x)[0].reshape(-1)
            reference=source._predict(x,cov_return_type=None)[0].reshape(-1)
            if not np.allclose(predicted,reference,rtol=1e-11,atol=1e-10):
                raise ValueError('Mean-only predictor parity failed')
            parity.append(float(np.max(np.abs(predicted-reference))))
        # Exclude the training benchmark target's own model from its sources.
        if name!=task:
            means.append(compact);names.append(name);predictions.append(compact.predict(x)[0].reshape(-1))
        atomic(ROOT/'prefilter/export_progress.json',dict(completed=i+1,total=len(bank.tasks),at=time.time()))
    atomic(ROOT/'prefilter/mean_models.json',dict(source_models=len(bank.tasks),hashes=hashes,
        model_hashes=cfg['rgpe_model_hashes'],corpus_sha256=cfg['corpus_sha256'],
        vae_sha256=cfg['vae_sha256'],mean_parity_errors=parity,seconds=time.monotonic()-started))
    chosen,losses=select_indices(np.asarray(predictions),y,80)
    keep=sorted(chosen.tolist());short=[means[i] for i in keep]
    selected=[names[i] for i in keep]
    cs=ConfigurationSpace();cs.add_hyperparameters([
        UniformFloatHyperparameter('z%03d'%i,0.,1.) for i in range(64)])
    types,bounds=get_types(cs,None);rng=np.random.RandomState(137)
    target=get_gaussian_process(cs,types,bounds,rng,None)
    t=time.monotonic()
    with exact_objective(target):target.train(x.astype(np.float64),y)
    target_seconds=time.monotonic()-t
    report=dict(training_task=task,initial_observations=100,source_target_overlap=False,
        sql_calls=0,gpu_calls=0,target_fit_seconds=target_seconds,
        one_time_mean_export_screen_seconds=time.monotonic()-started,comparisons=[])
    for label,models,tasks in [('all_sources_bootstrap100',means,names),('top80_bootstrap100',short,selected)]:
        tick=time.monotonic()
        weights,drop=compute_rank_weights(x,(y-y.mean())/(float(y.std()) or 1.),
            models,copy.deepcopy(target),100,'bootstrap','probabilistic-ld',800,np.random.RandomState(61))
        weighting=time.monotonic()-tick
        if not np.isclose(weights.sum(),1.) or len(weights)!=len(models)+1:raise ValueError('Invalid weights')
        active=SourceBank(dict(cfg,rgpe_sources=tasks));active.target=target
        ensemble=SimpleNamespace(model_list_=active,weights_=weights,
            Y_mean_=float(y.mean()),Y_std_=float(y.std()) or 1.,variance_mode='average')
        candidates=np.random.RandomState(71).uniform(size=(200,64)).astype(np.float32)
        tick=time.monotonic();mu,cov,info=merge_posterior(ensemble,candidates,source_output='standardized')
        merge=time.monotonic()-tick
        draws,_=sample_posterior(mu,cov,10,71)
        if draws.shape!=(10,200) or not np.isfinite(draws).all():raise ValueError('Invalid draws')
        report['comparisons'].append(dict(label=label,sources=len(models),bootstrap_samples=100,
            weight_seconds=weighting,merge_seconds=merge,nonzero_weights=int(np.count_nonzero(weights)),
            target_weight=float(weights[-1]),posterior_info=info))
        atomic(ROOT/'evidence/cpu_benchmark.json',report)
    report.update(passed=True,at=time.time())
    atomic(ROOT/'evidence/cpu_benchmark.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
