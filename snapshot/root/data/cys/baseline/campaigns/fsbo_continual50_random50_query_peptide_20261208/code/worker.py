"""Durable FSBO evaluation; scored oracle calls are never repeated after recovery."""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import signal
import subprocess
import sys
import time
import urllib.request
from common import ROOT,MODEL_PY,read,sha,save,load,atomic,configure,bind_threads,lock,verify_pins

class Models:
    def __init__(self,recipe,cpus):
        from peptide_transfer_models import receive,send
        self.receive,self.send=receive,send
        self.p=subprocess.Popen([MODEL_PY,'-u',str(ROOT/'code/model.py'),'--recipe',str(recipe),'--cpus',','.join(map(str,cpus))],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.last_sample=None
    def request(self,op,**values):
        self.send(self.p.stdin,dict(op=op,**values));reply=self.receive(self.p.stdout)
        if reply is None or 'error' in reply:raise RuntimeError(str(reply))
        return reply['result']
    def close(self):
        # Cleanup must not replace the inference/SQL exception that caused it.
        try:
            if self.p.poll() is None:
                try:self.send(self.p.stdin,dict(op='close'))
                except (BrokenPipeError,OSError):pass
                try:self.p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.p.terminate()
                    try:self.p.wait(timeout=5)
                    except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
        except (BrokenPipeError,OSError):pass
        finally:
            for pipe in (self.p.stdin,self.p.stdout):
                try:pipe.close()
                except (BrokenPipeError,OSError):pass

class Peptide:
    def __init__(self,port):
        self.url='http://127.0.0.1:%d/rpc'%port;self.token=(ROOT/'services/token').read_text().strip()
    def request(self,op,**values):
        req=urllib.request.Request(self.url,data=pickle.dumps(dict(op=op,seed=values.pop('seed',123),**values),protocol=4),headers={'Authorization':'Bearer '+self.token})
        # No automatic RPC retry: unknown oracle outcomes require an audit.
        with urllib.request.urlopen(req,timeout=600) as r:reply=pickle.loads(r.read())
        if 'error' in reply:raise RuntimeError(reply['error'])
        return reply['result']
    def encode(self,sequences):
        import numpy as np
        return np.concatenate([self.request('encode',sequences=sequences[i:i+128]) for i in range(0,len(sequences),128)])
    def decode(self,z):return self.request('decode',z=z,seed=int(__import__('torch').randint(0,2**31-1,(1,)).item()))

def query_measurement(native_oracle,plan,timeout):
    try:return native_oracle(plan,timeout)
    except __import__('psycopg').Error as exc:
        if exc.sqlstate!='53400':raise
        return dict(runtime=min(native_oracle.worst_runtime,timeout*2),censored=1,status='query_resource_error',sqlstate=exc.sqlstate,error=str(exc),resource_limit='temp_file_limit',failed_measurement_not_retried=True)

def snapshot_rng():
    import numpy as np,torch
    return random.getstate(),np.random.get_state(),torch.get_rng_state()
def restore_rng(s):
    import numpy as np,torch
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2])

def recover_returned_call(directory,identity):
    marker=directory/'oracle_unknown.json'
    if not marker.exists():return
    unknown=read(marker)
    if unknown['identity']!=identity:raise RuntimeError('Oracle identity mismatch')
    if 'item' in unknown:
        receipt=directory/('event%d.item%d.pkl'%(unknown['event'],unknown['item']))
        if not receipt.exists():raise RuntimeError('Unresolved SQL outcome; audit required')
        row=load(receipt)
        if row['plan']!=unknown['candidate']['plan']:raise RuntimeError('SQL receipt mismatch')
    else:
        receipt=directory/('event%d.oracle.pkl'%unknown['event'])
        if not receipt.exists():raise RuntimeError('Unresolved APEX outcome; audit required')
        if load(receipt)['sequences']!=unknown['sequences']:raise RuntimeError('APEX receipt mismatch')
    marker.unlink()

def run(a):
    cpus=list(map(int,a.cpus.split(',')));limits=configure(cpus)
    cfg=verify_pins();r=read(a.recipe);domain=r['domain'];spec=cfg['domains'][domain]
    assert a.task in r['tasks'];assert sha(r['fsbo_weights'])==r['fsbo_weights_sha256']
    import numpy as np,torch
    from peptide_transfer_eval import constraint_model,BridgeModel,bo
    if domain=='query':
        from query_fsbo_eval import peptide_turbo,query
        from query_plan_codec import canonical_context
        turbo=peptide_turbo(r)
    else:
        sys.path.insert(0,spec['cpu_upstream'])
        from lolbo.utils.bo_utils import turbo
        from lolbo.utils.utils import update_surr_model
    bind_threads(cpus)
    directory=Path(a.recipe).parent/'runs'/a.task;directory.mkdir(parents=True,exist_ok=True)
    identity=dict(task=a.task,recipe_sha256=sha(a.recipe),vae_sha256=spec['vae_sha256'],fsbo_weights_sha256=r['fsbo_weights_sha256'])
    stopping=[False]
    def stop(*args):stopping[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with lock(ROOT/'locks'/(domain+'_'+a.task+'.lock')):
        if (directory/'complete.json').exists():return
        if domain=='query':
            os.environ.update(DB_HOST='127.0.0.1',DB_PORT=str(a.db_port),DB_NAME='imdb',DB_USER='imdb',DB_PASSWORD='imdb')
            context,canonical,crossjoin=canonical_context(Path(spec['native']),a.task)
            from query_random_init import ensure
            # Fixed 100s penalty before the initial pool has a measured worst
            # runtime; timeouts remain censored at the actual 50s timeout.
            initial_native=query.RuntimeOracle(context,100.)
            pool=ensure(a.task,lambda plan,timeout:query_measurement(initial_native,plan,timeout),
                lambda:stopping[0] or (ROOT/'STOP').exists())
            if pool is None:return
            atomic(directory/'initialization.json',dict(source=pool['source'],
                sha256=sha(Path(pool['source'])/'complete.json'),identity=pool['identity']))
            from campaign_query_vae import QueryVAEBackend
            fallback=min((x for x in pool['rows'] if not x['censored'] and not crossjoin(x['plan'])),key=lambda x:x['runtime'])['plan']
            client=QueryVAEBackend(a.vae_pool,a.task,fallback,seed=cfg['seed'])
            native_oracle=query.RuntimeOracle(context,max(x['runtime'] for x in pool['rows']))
            def oracle(plan,timeout):return query_measurement(native_oracle,plan,timeout)
            def key(row):return tuple(row['plan'])
        else:
            pool=read(ROOT/domain/'initialization.json')[a.task]
            client=Peptide(a.peptide_port)
            def key(row):return row['sequence']
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
        statepath=directory/'state.pkl'
        if statepath.exists():s=load(statepath);assert s['identity']==identity
        else:
            rows=pool['rows']
            featurepath=ROOT/'query'/'random_initialization'/a.task/'author_features.pkl'
            if domain=='query' and featurepath.exists():features=load(featurepath)
            else:
                features=client.encode([x['plan'] for x in rows] if domain=='query' else [x['sequence'] for x in rows])
                if domain=='query':save(featurepath,features)
            features=np.asarray(features,dtype=np.float32);assert features.shape==(spec['initialization'],spec['dimension'])
            assert np.isfinite(features).all()
            s=dict(identity=identity,rows=rows,features=features,rounds=0,proposals=0,fresh=0,cache_hits=0,cache_only=0,
                trust=turbo.TurboState(dim=spec['dimension'],batch_size=spec['batch_size'],best_value=max(x['score'] for x in rows if x['feasible']),
                    **({'best_constraint_values':torch.tensor([0.])} if domain=='peptide' else {})),constraint_weights=None,rng=snapshot_rng())
            save(statepath,s)
        restore_rng(s['rng']);model=Models(a.recipe,cpus)
        constraint=mll=None
        if domain=='peptide':constraint,mll=constraint_model(r,s['features'],s['constraint_weights'])
        restore_rng(s['rng'])
        low=np.asarray(spec['lower']);scale=np.asarray(spec['upper'])-low;scale=np.where(scale>0,scale,1)
        def normal(x):return ((np.asarray(x)-low)/scale).astype(np.float32)
        def finished():return s['proposals']>=spec['fresh_budget'] if domain=='query' else s['fresh']>=spec['fresh_budget']
        def status(name):
            return dict(identity=identity,status=name,rounds=s['rounds'],proposals=s['proposals'],fresh_evaluations=s['fresh'],cache_hits=s['cache_hits'],
                observations=len(s['rows']),unique_configurations=len({key(x) for x in s['rows']}),
                best_objective=min(-x['score'] for x in s['rows'] if x['feasible']),at=time.time(),cpu_group=cpus)
        try:
            while not finished():
                pendingpath=directory/'pending.pkl'
                if pendingpath.exists():
                    pending=load(pendingpath);assert pending['identity']==identity
                    if pending['event']<=s['rounds']:pendingpath.unlink();continue
                    assert pending['event']==s['rounds']+1
                else:
                    if stopping[0] or (ROOT/'STOP').exists():break
                    unique={}
                    for i,row in enumerate(s['rows']):
                        if not row.get('censored',False):unique.setdefault(key(row),i)
                    indices=list(unique.values());x=s['features'][indices];rows=[s['rows'][i] for i in indices]
                    started=time.monotonic();fit=model.request('fit',x=normal(x),score=np.asarray([x['score'] for x in rows]),seed=cfg['seed']+s['rounds'])
                    feasible=np.asarray([x['feasible'] for x in rows]);tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor([x['score'] for x in rows],dtype=torch.float32).view(-1,1)
                    remaining=spec['fresh_budget']-(s['proposals'] if domain=='query' else s['fresh']);count=min(spec['batch_size'],remaining)
                    if domain=='peptide':
                        allx=torch.tensor(s['features'],dtype=torch.float32)
                        c=torch.tensor([.75-bo.similarity(x['sequence'],pool['reference']) for x in s['rows']],dtype=torch.float32)
                        cx,cy,epochs=(allx,c,20) if s['rounds']==0 else (allx[-50:],c[-50:],2)
                        mll.num_data=len(allx);constraint=update_surr_model(constraint,mll,.001,cx,cy,epochs)
                        s['constraint_weights']=bo.cpu_copy(constraint.state_dict())
                    bridge=BridgeModel(model,r)
                    with torch.no_grad():z=turbo.generate_batch(s['trust'],bridge,tx[feasible],ty[feasible],count,n_candidates=5000,device=torch.device('cpu'),
                        **({'constraint_model_list':[constraint]} if domain=='peptide' else {}))
                    assert z.shape==(count,spec['dimension']) and torch.isfinite(z).all()
                    decoded=client.decode(z.numpy().tolist(),seed=int(torch.randint(0,2**31-1,(1,)).item())) if domain=='query' else client.decode(z.numpy())
                    candidates=[dict(plan=canonical(x['plan']),decode_provenance=x) for x in decoded] if domain=='query' else [dict(sequence=x) for x in decoded]
                    pending=dict(identity=identity,event=s['rounds']+1,candidates=candidates,fit=fit,proposal_seconds=time.monotonic()-started,rng=snapshot_rng(),trust=s['trust'],constraint_weights=s['constraint_weights'])
                    save(pendingpath,pending)
                restore_rng(pending['rng']);s['trust']=pending['trust'];s['constraint_weights']=pending['constraint_weights']
                if domain=='peptide':constraint.load_state_dict(s['constraint_weights'],strict=True)
                recover_returned_call(directory,identity)
                known={key(row):row for row in s['rows']};scoredpath=directory/('event%d.scored.pkl'%pending['event'])
                if scoredpath.exists():scored=load(scoredpath)
                else:
                    scored=[]
                    peptide_scores={}
                    if domain=='peptide':
                        requested=list(dict.fromkeys(c['sequence'] for c in pending['candidates'] if c['sequence'] not in known))
                        for sequence in requested:bo.validate_sequence(sequence)
                        batchpath=directory/('event%d.oracle.pkl'%pending['event'])
                        if requested:
                            if batchpath.exists():receipt=load(batchpath);assert receipt['sequences']==requested
                            else:
                                atomic(directory/'oracle_unknown.json',dict(identity=identity,event=pending['event'],sequences=requested,started=time.time()))
                                values=client.request('oracle',sequences=requested)
                                assert len(values)==len(requested) and np.isfinite(values).all()
                                receipt=dict(sequences=requested,scores=[float(x) for x in values]);save(batchpath,receipt)
                                (directory/'oracle_unknown.json').unlink()
                            peptide_scores=dict(zip(requested,receipt['scores']))
                    for i,candidate in enumerate(pending['candidates']):
                        itempath=directory/('event%d.item%d.pkl'%(pending['event'],i))
                        if itempath.exists():row=load(itempath)
                        elif key(candidate) in known:row=dict(known[key(candidate)],cached=True,phase='acquisition')
                        else:
                            if domain=='query':
                                atomic(directory/'oracle_unknown.json',dict(identity=identity,event=pending['event'],item=i,candidate=candidate,started=time.time()))
                                result=oracle(candidate['plan'],50.);row=dict(candidate,score=-float(result['runtime']),runtime=float(result['runtime']),censored=bool(result['censored']),feasible=not result['censored'],measurement=result,cached=False,phase='acquisition')
                            else:
                                score=peptide_scores[candidate['sequence']];row=dict(candidate,score=score,mic=-score,censored=False,feasible=bo.similarity(candidate['sequence'],pool['reference'])>=.75,cached=False,phase='acquisition')
                            save(itempath,row)
                            if domain=='query':(directory/'oracle_unknown.json').unlink()
                        scored.append(row);known[key(row)]=row
                    save(scoredpath,scored)
                # Immutable per-item receipts make a fully returned call recoverable even
                # if termination occurs before the unknown marker can be removed.
                if not (directory/('event%d.features.pkl'%pending['event'])).exists():
                    knownz={key(row):z for row,z in zip(s['rows'],s['features'])};new={}
                    for row in scored:
                        if key(row) not in knownz:new.setdefault(key(row),row)
                    if new:
                        newrows=list(new.values());encoded=client.encode([x['plan'] for x in newrows] if domain=='query' else [x['sequence'] for x in newrows])
                        knownz.update(zip(new,encoded))
                    features=np.stack([knownz[key(x)] for x in scored]);save(directory/('event%d.features.pkl'%pending['event']),features)
                features=load(directory/('event%d.features.pkl'%pending['event']))
                fresh=sum(not row['cached'] for row in scored);s['fresh']+=fresh;s['proposals']+=len(scored);s['cache_hits']+=len(scored)-fresh
                s['cache_only']=s['cache_only']+len(scored) if not fresh else 0
                s['rows'].extend(scored);s['features']=np.concatenate([s['features'],features]);s['rounds']+=1
                scores=torch.tensor([row['score'] for row in scored if row['feasible']],dtype=torch.float32).view(-1,1)
                if domain=='peptide':
                    constraints=torch.tensor([[.75-bo.similarity(row['sequence'],pool['reference'])] for row in scored])
                    turbo.update_state(s['trust'],torch.tensor([row['score'] for row in scored]).view(-1,1),constraints)
                else:turbo.update_state(s['trust'],scores if len(scores) else torch.tensor([[s['trust'].best_value]]),None)
                if s['trust'].restart_triggered:
                    s['trust']=turbo.TurboState(dim=spec['dimension'],batch_size=spec['batch_size'],best_value=max(x['score'] for x in s['rows'] if x['feasible']),**({'best_constraint_values':torch.tensor([0.])} if domain=='peptide' else {}))
                s['rng']=snapshot_rng();save(statepath,s);pendingpath.unlink()
                atomic(directory/'status.json',status('running'));print(json.dumps(status('running')),flush=True)
                if domain=='peptide' and s['cache_only']>=1000:raise RuntimeError('1000 cache-only proposals; task requires review')
                if stopping[0] or (a.stop_after_events and s['rounds']>=a.stop_after_events):break
            if finished():
                if domain=='peptide':assert s['fresh']==3750 and len({key(x) for x in s['rows']})==4000
                else:assert len(s['rows'])==800 and s['proposals']==750
                h=dict(status('complete'),observations=s['rows']);atomic(directory/'history.json',h)
                temp=directory/'training.tmp.npz'
                first={};keep=[]
                for row in s['rows']:
                    k=key(row);keep.append(k not in first and not row.get('censored',False));first.setdefault(k,True)
                np.savez(temp,X=s['features'],score=np.asarray([x['score'] for x in s['rows']]),uncensored=np.asarray([not x.get('censored',False) for x in s['rows']]),first_configuration=np.asarray(keep))
                temp.replace(directory/'training.npz')
                atomic(directory/'complete.json',dict(status('complete'),history_sha256=sha(directory/'history.json'),state_sha256=sha(statepath),training_sha256=sha(directory/'training.npz')))
            else:atomic(directory/'status.json',status('paused'))
        finally:model.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',required=True);p.add_argument('--task',required=True);p.add_argument('--cpus',required=True);p.add_argument('--db-port',type=int);p.add_argument('--vae-pool');p.add_argument('--peptide-port',type=int);p.add_argument('--stop-after-events',type=int);a=p.parse_args()
    run(a)

if __name__=='__main__':main()
