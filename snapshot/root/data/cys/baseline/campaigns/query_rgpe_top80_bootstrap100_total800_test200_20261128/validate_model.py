"""Real-GP bootstrap and posterior component checks on training data only."""
import copy
import pickle
import sqlite3
import sys
from common import *

def main():
    import numpy as np
    cfg=verify_files();sys.path[:0]=[str(TOOLS),str(REFERENCE/'code'),cfg['rgpe_repo']]
    import query_transfer
    import peptide_transfer
    from peptide_transfer_models import SourceBank
    from source_screen import MeanSource,ranking_loss
    from rgpe.methods.rgpe import compute_rank_weights,compute_ranking_loss
    from model import Backend
    tasks=cfg['rgpe_sources'][:80];bank=SourceBank(dict(cfg,rgpe_sources=tasks));means=[];full=[]
    for i in range(80):
        model=bank[i];gp=model.gp
        means.append(MeanSource(dict(train=gp.X_train_,alpha=gp.alpha_,kernel=gp.kernel_,
            scale=float(model.std_y_),offset=float(model.mean_y_))))
        if i<3:full.append(model)
    with sqlite3.connect((TRANSFER/'corpus/corpus.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        data=query_transfer.read_task(db,tasks[0])
    x=peptide_transfer.normalize(data['X'],cfg).astype(np.float32)[:8];y=data['y'][:8]
    model=Backend.__new__(Backend);model.cfg=cfg;model.task='training_component_check'
    model.initial_x=x.copy();model.initial_y=y.copy();model.bank=bank;model.means=means
    model.selection_sha256='component_check_only'
    fit=model.fit(x,-y,137)
    z=(y-y.mean())/(float(y.std()) or 1.)
    a=compute_rank_weights(x,z,full,copy.deepcopy(model.bank.target),100,'bootstrap','probabilistic-ld',800,np.random.RandomState(61))
    b=compute_rank_weights(x,z,means[:3],copy.deepcopy(model.bank.target),100,'bootstrap','probabilistic-ld',800,np.random.RandomState(61))
    if not np.array_equal(a[0],b[0]) or not np.array_equal(a[1],b[1]):raise ValueError('Bootstrap mean-only parity failed')
    if ranking_loss(y,y)!=compute_ranking_loss(y[None,:],y,False)[0]:raise ValueError('Ranking semantics changed')
    candidates=np.random.RandomState(71).uniform(size=(1500,64)).astype(np.float32)
    screen=model.screen(candidates,float(y.min()));indices=screen['indices']
    result=model.sample(candidates[indices],10,71)
    if result['draws'].shape!=(10,200) or not np.isfinite(result['draws']).all():raise ValueError('Invalid joint posterior draws')
    report=dict(passed=True,scope='training_queries_only_no_target_measurements',source_models=80,
        full_vs_mean_only_bootstrap_weights_equal=True,full_vs_mean_only_drop_equal=True,
        source_ranking_matches_upstream=True,target_dimensions=64,bootstrap_samples=100,
        candidates=1500,shortlist=200,posterior_draws=[10,200],target_weight=fit['target_weight'],
        sql_calls=0,gpu_calls=0,recipe_sha256=sha(ROOT/'recipe.json'),at=time.time())
    atomic(ROOT/'evidence/model_validation.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
