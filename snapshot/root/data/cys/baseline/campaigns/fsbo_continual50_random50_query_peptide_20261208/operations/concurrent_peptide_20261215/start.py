"""Audited handoff of stage control without signalling any evaluation worker."""
from pathlib import Path
import json,os,signal,sys,time
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
from common import read,atomic,verify_pins,ticks,spawn,PY,sha

def main():
    cfg=verify_pins()
    if len(sys.argv)>1:
        host=sys.argv[1]
        print(json.dumps(spawn('peptide_'+host+'_queue',[PY,'-u',str(OP/'host.py'),'--host',host])))
        return
    assert not (OP/'handoff.json').exists(), 'Inspect existing handoff before retrying'
    state=read(R/'state.json');assert state['status']=='evaluating' and state['domain']=='query' and state['group']==4
    old=read(R/'processes/scheduler.json')
    assert ticks(old['pid'])==str(old['start_ticks'])
    p=read(R/'query/group4/runs/CEB_11A44/process.json')
    assert p['host']=='Controller' and ticks(p['pid'])==str(p['start_ticks'])
    assert sum(len(read(R/'dispatch'/(host+'.json'))['live']) for host in cfg['hosts'])==1
    assert all(read(R/'query'/('training_after%d'%g)/'status.json')['status']=='complete' for g in (1,2,3))
    assert not (R/'STOP').exists() and not (R/'PAUSE').exists()
    atomic(OP/'before.json',dict(at=time.time(),old_scheduler=old,query_process=p,state=state,
        config_sha256=sha(R/'config.json'),recipe_sha256=sha(R/'peptide/group1/recipe.json'),
        operational_code_sha256={n:sha(OP/n) for n in ['host.py','scheduler.py','start.py']}))
    os.kill(old['pid'],signal.SIGTERM)
    for _ in range(100):
        if ticks(old['pid'])!=str(old['start_ticks']):break
        time.sleep(.1)
    else:raise RuntimeError('Original scheduler did not stop')
    assert ticks(p['pid'])==str(p['start_ticks'])
    atomic(R/'state.json',dict(status='concurrent',query=dict(status='evaluating',group=4),peptide=dict(status='starting',group=1),at=time.time()))
    atomic(R/'peptide_state.json',dict(status='evaluating',domain='peptide',group=1,recipe=str(R/'peptide/group1/recipe.json'),at=time.time()))
    scheduler=spawn('concurrent_scheduler',[PY,'-u',str(OP/'scheduler.py')])
    atomic(OP/'handoff.json',dict(at=time.time(),scheduler=scheduler,query_worker_preserved=True,prior_scheduler_stopped=True))
    print(json.dumps(read(OP/'handoff.json')))

if __name__=='__main__':main()
