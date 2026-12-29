"""Fix each query's top80 sources using only its pinned starting observations."""
import pickle
import sys
from common import *


def main():
    import numpy as np
    cfg=verify_files()
    sys.path[:0]=[str(REFERENCE/'code'),str(TOOLS),cfg['rgpe_repo']]
    from source_screen import MeanSource,select_indices
    index=load(ROOT/'prefilter/mean_models.json')
    if (index['model_hashes']!=cfg['rgpe_model_hashes'] or
            index['corpus_sha256']!=cfg['corpus_sha256'] or index['vae_sha256']!=cfg['vae_sha256']):
        raise ValueError('Mean model bank provenance mismatch')
    inputs={};parts=[];offsets={};offset=0
    for task in cfg['tasks']:
        path=ROOT/'initialization'/(task+'.npz')
        metadata=load(path.with_suffix('.json'))
        if (metadata['sha256']!=sha(path) or metadata['recipe_sha256']!=sha(ROOT/'recipe.json')
                or metadata['rows']!=cfg['warm_start_rows']):raise ValueError('Initial observations differ')
        with np.load(str(path)) as data:
            if len(data['usable'])!=cfg['warm_start_rows']:raise ValueError('Incorrect initialization count')
            x=data['x'][data['usable']].copy();y=data['runtime'][data['usable']].copy()
        if len(y)<1:raise ValueError('No uncensored initial observation')
        inputs[task]=(x,y);offsets[task]=(offset,offset+len(y));offset+=len(y);parts.append(x)
    combined=np.concatenate(parts)
    predictions=np.empty((len(cfg['rgpe_sources']),len(combined)),dtype=np.float64)
    started=time.monotonic()
    for i,name in enumerate(cfg['rgpe_sources']):
        path=ROOT/'prefilter/mean_models'/(name+'.pkl')
        if sha(path)!=index['hashes'][name]:raise ValueError('Mean predictor changed')
        with path.open('rb') as f:source=MeanSource(pickle.load(f))
        # MeanSource never requests or computes predictive variance.
        predictions[i]=source.predict(combined)[0].reshape(-1)
        atomic(ROOT/'prefilter/progress.json',dict(completed=i+1,total=len(cfg['rgpe_sources']),at=time.time()))
    if not np.isfinite(predictions).all():raise ValueError('Nonfinite source prediction')
    for task in cfg['tasks']:
        lo,hi=offsets[task]
        if hi-lo<2:
            atomic(ROOT/'prefilter'/task/'selection.json',dict(task=task,deferred=True,
                reason='one_unique_uncensored_Bao_point',recipe_sha256=sha(ROOT/'recipe.json'),
                initialization_sha256=sha(ROOT/'initialization'/(task+'.npz'))))
            continue
        chosen,losses=select_indices(predictions[:,lo:hi],inputs[task][1],80)
        selected=[cfg['rgpe_sources'][i] for i in sorted(chosen.tolist())]
        atomic(ROOT/'prefilter'/task/'selection.json',dict(task=task,observations=hi-lo,
            initial_rows=cfg['warm_start_rows'],candidate_sources=len(cfg['rgpe_sources']),
            retained_sources=80,selected_tasks=selected,
            ranked_selected_tasks=[cfg['rgpe_sources'][i] for i in chosen],
            source_losses={name:int(losses[i]) for i,name in enumerate(cfg['rgpe_sources'])},
            light_model_hashes={name:index['hashes'][name] for name in selected},
            recipe_sha256=sha(ROOT/'recipe.json'),
            initialization_sha256=sha(ROOT/'initialization'/(task+'.npz')),
            fixed_for_all_rounds=True,policy='ordered_pair_strict_comparisons_with_inventory_order_ties'))
    atomic(ROOT/'prefilter/complete.json',dict(tasks=len(cfg['tasks']),
        sources=len(cfg['rgpe_sources']),selected_per_task=80,
        recipe_sha256=sha(ROOT/'recipe.json'),seconds=time.monotonic()-started,at=time.time()))


if __name__=='__main__':main()
