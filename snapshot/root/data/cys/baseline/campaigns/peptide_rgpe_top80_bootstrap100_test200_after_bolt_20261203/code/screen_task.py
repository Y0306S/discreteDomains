"""Select historical sources once using only this target's 100 initial observations."""
import argparse
import json
import pickle
import time
import numpy as np
from source_screen import ROOT, MeanSource, atomic, digest, select_indices


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);a=p.parse_args()
    recipe=json.loads((ROOT/'rgpe/recipe.json').read_text())
    if a.task not in recipe['allowed_tasks']:raise ValueError('Task outside test split')
    directory=ROOT/'prefilter'/a.task
    if (directory/'selection.json').exists():return
    initial=np.load(str(directory/'initialization.npz'))
    if initial['x'].shape!=(100,256):raise ValueError('Wrong initialization shape')
    inventory=recipe['rgpe_sources'];hashes=json.loads((ROOT/'prefilter/mean_model_hashes.json').read_text())
    predictions=np.empty((len(inventory),100));started=time.monotonic()
    for i,task in enumerate(inventory):
        path=ROOT/'prefilter/mean_models'/(task+'.pkl')
        if digest(path)!=hashes[task]:raise ValueError('Compact source changed: '+task)
        with path.open('rb') as f:state=pickle.load(f)
        if state['task']!=task or state['model_sha256']!=recipe['rgpe_model_hashes'][task]:
            raise ValueError('Source identity mismatch')
        predictions[i]=MeanSource(state).predict(initial['x'])[0].reshape(-1)
        if (i+1)%25==0:
            atomic(directory/'progress.json',dict(completed=i+1,total=len(inventory),seconds=time.monotonic()-started))
    chosen,losses=select_indices(predictions,initial['mic'],80)
    selected=[inventory[i] for i in sorted(chosen.tolist())]
    np.savez(str(directory/'source_predictions.npz'),means=predictions,losses=losses)
    atomic(directory/'selection.json',dict(format='rgpe-initial-top80-v1',task=a.task,
        observations=100,candidate_sources=800,retained_sources=80,
        policy='ordered_pair_ranking_loss_mean_only',tie_break='original_inventory_index',
        fixed_for_all_rounds=True,initialization_sha256=digest(directory/'initialization.npz'),
        recipe_sha256=digest(ROOT/'rgpe/recipe.json'),selected_tasks=selected,
        ranked_selected_tasks=[inventory[i] for i in chosen],
        sources=[dict(task=t,loss=int(losses[i]),selected=i in set(chosen.tolist()),
            model_sha256=recipe['rgpe_model_hashes'][t]) for i,t in enumerate(inventory)],
        light_model_hashes={t:hashes[t] for t in selected},seconds=time.monotonic()-started))


if __name__=='__main__':main()
