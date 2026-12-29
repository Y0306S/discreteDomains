"""Independent peptide cohorts while the existing final query worker drains."""
from pathlib import Path
import sys,time,traceback
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'code'))
from common import ROOT,PY,read,sha,atomic,lock,verify_pins
from scheduler import group_recipe,validate_group,remote

def query_progress(cfg):
    if not (R/'query/group4/validated.json').exists():
        validate_group(cfg,'query',4)
    return dict(complete=sum(len(list((R/'query'/('group%d'%g)/'runs').glob('*/complete.json'))) for g in range(1,5)),
        validated=(R/'query/group4/validated.json').exists())

def main():
    cfg=verify_pins()
    # Retain the original scheduler lock, preventing competing stage promotion.
    with lock(R/'queue.lock'):
        for group in range(1,5):
            recipe=group_recipe(cfg,'peptide',group)
            while True:
                if (R/'STOP').exists():return
                if (R/'PAUSE').exists():time.sleep(5);continue
                q=query_progress(cfg)
                atomic(R/'state.json',dict(status='concurrent',query=q,peptide=dict(status='evaluating',group=group),at=time.time()))
                atomic(R/'peptide_state.json',dict(status='evaluating',domain='peptide',group=group,recipe=str(recipe),at=time.time()))
                if validate_group(cfg,'peptide',group):break
                time.sleep(10)
            if group<4:
                label=R/'peptide'/('training_after%d'%group);status=label/'status.json'
                atomic(R/'peptide_state.json',dict(status='training',domain='peptide',after_group=group,at=time.time()))
                if not status.exists() or read(status).get('status')!='complete':
                    remote('LLMOptimizer4',[PY,str(R/'code/control.py'),'training','--domain','peptide','--after-group',str(group)])
                    while not status.exists() or read(status).get('status')!='complete':
                        if (R/'STOP').exists():return
                        if status.exists() and read(status).get('status') in ('failed','paused'):raise RuntimeError('Peptide training requires recovery')
                        process=read(R/'processes'/('peptide_training%d.json'%group))
                        probe=remote('LLMOptimizer4',['/usr/bin/python3','-c',
                            "from pathlib import Path; p=Path('/proc/%d/stat'); print((lambda v:v[19] if v[0]!='Z' else 'zombie')(p.read_text().rsplit(')',1)[1].split()) if p.exists() else 'absent')"%process['pid']]).strip()
                        if probe!=str(process['start_ticks']):
                            if not status.exists() or read(status).get('status')!='complete':raise RuntimeError('Trainer exited before validation')
                        atomic(R/'state.json',dict(status='concurrent',query=query_progress(cfg),peptide=dict(status='training',after_group=group),at=time.time()))
                        time.sleep(30)
        atomic(R/'peptide_state.json',dict(status='complete',completed=200,at=time.time()))
        while not query_progress(cfg)['validated']:
            if (R/'STOP').exists():return
            atomic(R/'state.json',dict(status='concurrent',query=query_progress(cfg),peptide=dict(status='complete',completed=200),at=time.time()))
            time.sleep(15)
        atomic(R/'state.json',dict(status='complete',completed=dict(query=200,peptide=200),at=time.time()))

if __name__=='__main__':
    try:main()
    except Exception:
        atomic(R/'peptide_state.json',dict(status='held_for_review',error=traceback.format_exc(),at=time.time()))
        raise
