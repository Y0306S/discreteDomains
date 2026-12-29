from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import sqlite3, json, sys, os, time
ROOT=Path(__file__).resolve().parents[2]
AUDIT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from campaign_io import verify_campaign
out={'at':time.time(),'utc':datetime.now(timezone.utc).isoformat(),'identity':verify_campaign(ROOT),'methods':{},'starts':{'generated':0,'target':2000,'tasks_ready':0},'nonfinite_production_examples':[]}
for p in (ROOT/'starts').glob('*.sqlite'):
 with sqlite3.connect(f'file:{p}?mode=ro',uri=True,timeout=30) as db:
  db.execute('BEGIN')
  out['starts']['generated']+=db.execute('select count(*) from rounds').fetchone()[0]
  state={k:json.loads(v) for k,v in db.execute('select key,value from state')}
  out['starts']['tasks_ready']+=bool(state.get('completion'))
for method in ['bolt','semanticopt']:
 counts=Counter();pauses=[]
 for p in (ROOT/'results'/method).glob('*.sqlite'):
  with sqlite3.connect(f'file:{p}?mode=ro',uri=True,timeout=30) as db:
   db.execute('BEGIN')
   state={k:json.loads(v) for k,v in db.execute("select key,value from state where key != 'snapshot'")}
   counts['tasks_started']+=1
   counts['tasks_complete']+=bool(state.get('completion'))
   counts['tasks_paused']+=bool(state.get('paused'))
   if state.get('paused'):
    pauses.append({'task':p.stem,'paused':state['paused']})
   counts['unsettled_started']+=bool(state.get('evaluation_started') and not state.get('evaluation_result'))
   for attempt,raw in db.execute('select attempt,payload from rounds'):
    row=json.loads(raw);counts['attempts']+=1;counts[row['status']]+=1
    if row.get('evaluation',{}).get('nonfinite_diagnostics'):
     counts['results_with_nonfinite_diagnostics']+=1
     out['nonfinite_production_examples'].append({'method':method,'task':p.stem,'attempt':attempt,'status':row['status'],'objective':row['evaluation'].get('objective'),'annotations':row['evaluation']['nonfinite_diagnostics']})
 out['methods'][method]={'counts':dict(counts),'paused':pauses}
out['handoff']=json.loads((ROOT/'services/handoff.json').read_text())
live=[];dead=[]
for worker in json.loads((ROOT/'services/workers.LLMOptimizer2.json').read_text()):
 pid=worker['pid']
 try:
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
  stat=Path(f'/proc/{pid}/stat').read_text().split()[2]
  ok='run_campaign_worker.py' in cmd and stat!='Z'
 except FileNotFoundError:ok=False
 (live if ok else dead).append(pid)
out['local_workers']={'alive':len(live),'missing_or_wrong':dead}
out['local_services']={}
for name in ['bolt_generator','semantic3','broker','handoff_supervisor']:
 pid=int((ROOT/f'services/{name}.pid').read_text())
 try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
 except FileNotFoundError:cmd='MISSING'
 out['local_services'][name]={'pid':pid,'command':cmd}
(AUDIT/'progress_after.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:({m:v['counts'] for m,v in val.items()} if k=='methods' else val) for k,val in out.items() if k not in ['local_services','nonfinite_production_examples']},indent=2))
print('Production nonfinite results:',len(out['nonfinite_production_examples']))
