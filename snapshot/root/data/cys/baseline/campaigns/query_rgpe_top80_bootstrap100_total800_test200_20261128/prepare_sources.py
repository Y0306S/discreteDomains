"""One shared screen: rank every eligible source on each query's initial points."""
import pickle
import sys
from common import *

def main():
    import numpy as np
    cfg=verify_files();verify_bolt_completion(cfg)
    if not load(ROOT/'initialization/complete.json',{}).get('tasks')==200:raise RuntimeError('Initialization not ready')
    sys.path[:0]=[str(REFERENCE/'code'),str(TOOLS),cfg['rgpe_repo']]
    from source_screen import MeanSource,select_indices
    from peptide_transfer_models import SourceBank
    bank=SourceBank(cfg);inputs={};offsets={};combined=[];offset=0
    for task in cfg['tasks']:
        with np.load(str(ROOT/'initialization'/(task+'.npz'))) as data:
            x=data['x'][data['usable']].copy();y=data['runtime'][data['usable']].copy()
        inputs[task]=(x,y);offsets[task]=(offset,offset+len(x));offset+=len(x);combined.append(x)
    combined=np.concatenate(combined);predictions=np.empty((len(bank.tasks),len(combined)))
    light=ROOT/'prefilter/mean_models';light.mkdir(parents=True,exist_ok=True)
    validation=[];started=time.monotonic()
    for i,task in enumerate(bank.tasks):
        model=bank[i];gp=model.gp
        state=dict(train=gp.X_train_,alpha=gp.alpha_,kernel=gp.kernel_,scale=float(model.std_y_),
            offset=float(model.mean_y_),task=task,model_sha256=cfg['rgpe_model_hashes'][task])
        compact=MeanSource(state);prediction=compact.predict(combined)[0].reshape(-1)
        if not np.isfinite(prediction).all():raise ValueError('Invalid source predictions '+task)
        if i<3:
            reference=model._predict(combined[:20],cov_return_type=None)[0].reshape(-1)
            if not np.allclose(prediction[:20],reference,rtol=1e-11,atol=1e-10):raise ValueError('Source mean parity failed')
            validation.append(dict(task=task,max_error=float(np.max(np.abs(prediction[:20]-reference)))))
        predictions[i]=prediction
        path=light/(task+'.pkl');temp=path.with_suffix('.tmp')
        with temp.open('wb') as stream:pickle.dump(state,stream,protocol=4)
        temp.replace(path)
        if (i+1)%25==0:atomic(ROOT/'prefilter/progress.json',dict(completed=i+1,total=len(bank.tasks),at=time.time()))
    light_hashes={task:sha(light/(task+'.pkl')) for task in bank.tasks}
    for task in cfg['tasks']:
        begin,end=offsets[task];chosen,losses=select_indices(predictions[:,begin:end],inputs[task][1],80)
        selected=[bank.tasks[i] for i in sorted(chosen.tolist())]
        atomic(ROOT/'prefilter'/task/'selection.json',dict(task=task,observations=end-begin,
            initial_rows=30,candidate_sources=len(bank.tasks),retained_sources=80,
            selected_tasks=selected,ranked_selected_tasks=[bank.tasks[i] for i in chosen],
            source_losses={name:int(losses[i]) for i,name in enumerate(bank.tasks)},
            light_model_hashes={name:light_hashes[name] for name in selected},
            recipe_sha256=sha(ROOT/'recipe.json'),initialization_sha256=sha(ROOT/'initialization'/(task+'.npz')),
            fixed_for_all_rounds=True,policy='ordered_pair_strict_comparisons_with_inventory_order_ties'))
    atomic(ROOT/'prefilter/complete.json',dict(tasks=200,sources=len(bank.tasks),selected_per_task=80,
        recipe_sha256=sha(ROOT/'recipe.json'),mean_only_validation=validation,
        seconds=time.monotonic()-started,sql_calls=0,at=time.time()))

if __name__=='__main__':main()
