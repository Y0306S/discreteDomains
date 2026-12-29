"""Continue the shared FSBO prior on source replay plus prior completed cohorts only."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import sqlite3
import signal
import sys
import time
from common import ROOT,read,sha,atomic,configure,allowed_training,verify_pins

def main():
    p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--after-group',type=int,required=True);p.add_argument('--cpus',required=True);p.add_argument('--steps',type=int);p.add_argument('--output');p.add_argument('--component',action='store_true');a=p.parse_args()
    cpus=list(map(int,a.cpus.split(',')));limits=configure(cpus);cfg=verify_pins();spec=cfg['domains'][a.domain]
    assert 1<=a.after_group<=3
    import numpy as np,torch
    sys.path.insert(0,'/root/data/cys/baseline/repos/FSBO')
    from fsbo_modules import FSBO
    directory=Path(a.output) if a.output else ROOT/a.domain/('training_after%d'%a.after_group);directory.mkdir(parents=True,exist_ok=True)
    if a.component:assert a.output and a.steps and a.steps<=1000
    previous=spec['base_weights'] if a.after_group==1 else str(ROOT/a.domain/('training_after%d'%(a.after_group-1))/'weights')
    ids=allowed_training(cfg,a.domain,a.after_group)
    expected=set(ids);assert len(expected)==a.after_group*50
    if a.component:ids=[];expected=set()
    tasks={};sources={};manifest=read(Path(spec['corpus'])/'manifest.json')
    low=np.asarray(spec['lower']);scale=np.asarray(spec['upper'])-low;scale=np.where(scale>0,scale,1.)
    def normalized(x):return ((x-low)/scale).astype(np.float32)
    db=sqlite3.connect('file:'+spec['corpus']+'/corpus.sqlite?mode=ro',uri=True)
    source_train=list(manifest['fsbo_train_tasks']);source_valid=list(manifest['fsbo_validation_tasks'])
    if a.component:source_train=source_train[:3];source_valid=source_valid[:2]
    selected=set(source_train+source_valid)
    for task in sorted(selected):
        payload_sha,payload=db.execute('SELECT payload_sha256,payload FROM tasks WHERE id=?',(task,)).fetchone()
        import hashlib
        assert hashlib.sha256(payload).hexdigest()==payload_sha==manifest['task_hashes'][task]
        with np.load(io.BytesIO(payload),allow_pickle=False) as data:
            y=-data['y'] if a.domain=='query' else data['y']
            tasks[task]=dict(X=normalized(data['X']),y=np.asarray(y,dtype=float))
    db.close()
    for group in ([] if a.component else range(1,a.after_group+1)):
        for task in spec['groups'][group-1]:
            run=ROOT/a.domain/('group%d'%group)/'runs'/task;receipt=read(run/'complete.json')
            assert receipt['status']=='complete' and receipt['training_sha256']==sha(run/'training.npz')
            assert receipt['identity']['vae_sha256']==spec['vae_sha256']
            with np.load(run/'training.npz',allow_pickle=False) as data:
                keep=data['uncensored'] & data['first_configuration'];x,y=data['X'][keep],data['score'][keep]
                # Repeated query plans use their first canonical encoding/outcome.
                tasks[task]=dict(X=normalized(x),y=np.asarray(y,dtype=float))
            sources[task]=receipt['training_sha256']
    assert set(sources)==expected
    train_ids=source_train+ids;valid_ids=source_valid
    assert not set(train_ids)&set(valid_ids) and not set(valid_ids)&set(t for g in spec['groups'] for t in g)
    steps=a.steps or cfg['meta_steps']
    identity=dict(component_only=a.component,domain=a.domain,after_group=a.after_group,prior_tasks=ids,prior_task_hashes=sources,
        parent_weights_sha256=sha(previous),source_corpus_sha256=sha(Path(spec['corpus'])/'manifest.json'),
        vae_sha256=spec['vae_sha256'],steps=steps,config_sha256=sha(ROOT/'config.json'),
        fixed_coordinate_normalization=True,source_replay=True,future_cohort_data_used=False)
    atomic(directory/'manifest.json',identity)
    torch.manual_seed(cfg['seed']);rng=np.random.RandomState(cfg['seed']);valid_rng=np.random.RandomState(cfg['seed']+1)
    scaled={}
    for task,data in tasks.items():
        y=data['y'];scaled[task]=(y-y.min())/(float(np.ptp(y)) or 1.)
    train={t:dict(X=tasks[t]['X'],y=tasks[t]['y'][:,None]) for t in train_ids}
    valid={t:dict(X=tasks[t]['X'],y=tasks[t]['y'][:,None]) for t in valid_ids}
    model=FSBO(train,valid,str(directory),hidden_size=[128,128],kernel='rbf',ard=False,batch_size=50)
    weights=torch.load(previous,map_location='cpu')
    model.model.load_state_dict(weights['gp'],strict=True);model.likelihood.load_state_dict(weights['likelihood'],strict=True);model.feature_extractor.load_state_dict(weights['net'],strict=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    validation=[]
    for task in valid_ids:
        order=valid_rng.permutation(len(tasks[task]['X']));n=min(50,max(1,len(order)//2));validation.append((task,order[:n],order[n:n+50]))
    def tensor(v):return torch.as_tensor(v,dtype=torch.float32)
    def validate():
        model.eval();losses=[]
        with torch.no_grad():
            for task,support,query in validation:
                data=tasks[task];model.model.set_train_data(model.feature_extractor(tensor(data['X'][support])),tensor(scaled[task][support]),strict=False)
                prediction=model.likelihood(model.model(model.feature_extractor(tensor(data['X'][query]))))
                losses.append(float(-prediction.log_prob(tensor(scaled[task][query]))/len(query)))
        result=float(np.mean(losses));assert np.isfinite(result);return result
    def save_weights():
        tmp=directory/'weights.tmp';torch.save(dict(gp=model.model.state_dict(),likelihood=model.likelihood.state_dict(),net=model.feature_extractor.state_dict()),str(tmp));tmp.replace(directory/'weights')
    checkpoint=directory/'training_state.pt';start=0;status={};best=float('inf');best_step=0;seen=set()
    if checkpoint.exists():
        saved=torch.load(str(checkpoint),map_location='cpu');assert saved['identity']==identity
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);rng.set_state(saved['rng']);torch.set_rng_state(saved['torch_rng'])
        start,best,best_step,seen=saved['step'],saved['best'],saved['best_step'],set(saved['seen'])
    else:
        # Keep the parent as a validation baseline; a harmful update is never promoted.
        best=validate();save_weights()
    stopping=[False]
    def stop(*args):stopping[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    started=time.monotonic()
    for step in range(start+1,steps+1):
        task=train_ids[step-1] if step<=len(train_ids) else train_ids[rng.randint(len(train_ids))]
        index=rng.choice(len(tasks[task]['X']),size=min(50,len(tasks[task]['X'])),replace=False)
        model.train();optimizer.zero_grad();x=tensor(tasks[task]['X'][index]);y=tensor(scaled[task][index])
        features=model.feature_extractor(x);model.model.set_train_data(features,y,strict=False);loss=-model.mll(model.model(features),y)
        if not torch.isfinite(loss):raise ValueError('Nonfinite FSBO meta loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite FSBO meta gradient')
        optimizer.step();seen.add(task)
        halt=stopping[0] or ((ROOT/'STOP').exists() and not a.component)
        if step%100==0 or step==steps or halt:
            score=validate()
            if score<best and (step>=len(train_ids) or a.steps):best,best_step=score,step;save_weights()
            saved=dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng.get_state(),torch_rng=torch.get_rng_state(),step=step,best=best,best_step=best_step,seen=sorted(seen))
            tmp=directory/'training_state.tmp';torch.save(saved,str(tmp));tmp.replace(checkpoint)
            status=dict(status='training',step=step,requested_steps=steps,best_validation_loss=best,best_step=best_step,trained_tasks=len(seen),elapsed_seconds=time.monotonic()-started)
            atomic(directory/'status.json',status);print(json.dumps(status),flush=True)
            if halt:
                status['status']='paused';atomic(directory/'status.json',status);return
    if not status:status=dict(status='training',step=start,requested_steps=steps,best_validation_loss=best,best_step=best_step,trained_tasks=len(seen))
    model.load_checkpoint(str(directory/'weights'));assert np.isclose(validate(),best,rtol=1e-5,atol=1e-5)
    if not a.steps:assert set(train_ids)<=seen
    status.update(status='complete',weights_sha256=sha(directory/'weights'),reload_verified=True,identity=identity)
    atomic(directory/'status.json',status);model.train_summary_writer.close();model.valid_summary_writer.close()

if __name__=='__main__':main()
