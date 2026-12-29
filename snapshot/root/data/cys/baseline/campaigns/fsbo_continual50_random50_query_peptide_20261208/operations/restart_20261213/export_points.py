"""Read-only export of every durable query point, retaining censoring and attempts."""
from pathlib import Path
import csv,json,math,pickle,re,sys,time
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
from common import read,load,sha,atomic

TASKS=['CEB_2A34','CEB_8A237']
def json_default(v):
 if hasattr(v,'tolist'):return v.tolist()
 if hasattr(v,'item'):return v.item()
 raise TypeError(type(v).__name__)

def main():
 stamp=time.strftime('%Y%m%d_%H%M%S');out=OP/'pointwise'/stamp;out.mkdir(parents=True,exist_ok=False)
 points=[];attempts=[];sources={};audits=[]
 def source(p):
  p=Path(p);sources[str(p)]=sha(p);return str(p)
 for task in TASKS:
  directory=R/'query/group2/runs'/task;initial=R/'query/random_initialization'/task
  pool=read(initial/'complete.json');source(initial/'complete.json');assert len(pool['rows'])==50
  rows={};origins={};seen={};best=None;fresh=0
  for i,row in enumerate(pool['rows']):
   p=initial/('item%02d.json'%i);assert sha(p)==pool['receipt_hashes'][p.name]
   assert read(p)==row;rows[i+1]=row;origins[i+1]=(source(p),True)
  events=sorted(directory.glob('event*.scored.pkl'),key=lambda p:int(re.fullmatch(r'event(\d+)\.scored.pkl',p.name).group(1)))
  for expected,p in enumerate(events,1):
   event=int(re.fullmatch(r'event(\d+)\.scored.pkl',p.name).group(1));assert event==expected
   scored=load(p);assert len(scored)==10;src=source(p)
   for i,row in enumerate(scored):
    step=50+(event-1)*10+i+1;assert step not in rows;rows[step]=row;origins[step]=(src,True)
  # A partly evaluated event can already have durable per-item receipts.
  # Include these points without inventing outcomes for its unfinished slots.
  for p in sorted(directory.glob('event*.item*.pkl')):
   m=re.fullmatch(r'event(\d+)\.item(\d+)\.pkl',p.name);event,item=map(int,m.groups());step=50+(event-1)*10+item+1
   row=load(p);src=source(p)
   if step in rows:
    assert rows[step]['plan']==row['plan'] and rows[step]['runtime']==row['runtime'] and rows[step]['censored']==row['censored']
   else:rows[step]=row;origins[step]=(src,False)
  # Cached slots have no new SQL receipt. Reconstruct only the evaluated
  # prefix of the pending event from its saved candidates and prior results.
  pendingpath=directory/'pending.pkl'
  if pendingpath.exists():
   from query_fsbo_eval import peptide_turbo
   peptide_turbo(read(R/'query/group2/recipe.json'))
   try:pending_bytes=pendingpath.read_bytes();pending=pickle.loads(pending_bytes)
   except FileNotFoundError:pending=None
   if pending and pending['event']==len(events)+1:
    known={tuple(v['plan']):v for step,v in sorted(rows.items()) if step<=50+10*len(events)}
    captured=out/(task+'.pending_snapshot.pkl');captured.write_bytes(pending_bytes)
    pending_source=source(captured)
    for i,candidate in enumerate(pending['candidates']):
     step=50+(pending['event']-1)*10+i+1;key=tuple(candidate['plan'])
     if step in rows:known[key]=rows[step]
     elif key in known and pending_source:
      rows[step]=dict(known[key],cached=True,phase='acquisition');origins[step]=(pending_source,False)
     else:break
  for step,row in sorted(rows.items()):
   value=float(row['runtime']);assert math.isfinite(value) and value>0 and float(row['score'])==-value
   key=tuple(row['plan']);initial_point=step<=50;cached=bool(row.get('cached',False));measurement=row['measurement'];exact=not row['censored'] and measurement['status']=='completed'
   if exact:best=value if best is None else min(best,value)
   new_measurement=initial_point or not cached
   if cached and not initial_point:
    assert key in seen,'Cached plan lacks an earlier measurement'
    prior=rows[seen[key]]
    assert prior['runtime']==row['runtime'] and prior['censored']==row['censored']
   elif key in seen:raise AssertionError('Unexpected repeated fresh measurement')
   if step>50 and not cached:fresh+=1
   event,item=(0,step-1) if initial_point else ((step-51)//10+1,(step-51)%10)
   point=dict(task=task,budget_step=step,phase='initialization' if initial_point else 'acquisition',event=event,item=item,
    committed_event=origins[step][1],plan=row['plan'],runtime_or_penalty_seconds=value,
    measured_runtime_seconds=value if exact else None,raw_score=float(row['score']),censored=bool(row['censored']),
    measurement_status=measurement['status'],cached=cached,new_measurement=new_measurement,
    source_budget_step=seen.get(key,step),measurement_attempt=int(measurement.get('measurement_attempt',1)),
    elapsed_seconds=measurement.get('elapsed_seconds'),statement_timeout_seconds=50.,
    best_uncensored_runtime_so_far=best,fresh_acquisition_measurements_so_far=fresh,source=origins[step][0],raw_record=row)
   points.append(point);seen.setdefault(key,step)
   if new_measurement:attempts.append(dict(task=task,budget_step=step,event=event,item=item,attempt=point['measurement_attempt'],outcome=measurement['status'],runtime_or_penalty_seconds=value,measured_runtime_seconds=point['measured_runtime_seconds'],censored=point['censored'],source=point['source']))
  recovery=OP/'remeasure'/task
  if (recovery/'returned.json').exists():
   old=read(recovery/'started.json');returned=read(recovery/'returned.json');source(recovery/'started.json');source(recovery/'returned.json')
   step=50+(old['event']-1)*10+old['item']+1
   attempts.append(dict(task=task,budget_step=step,event=old['event'],item=old['item'],attempt=1,
    outcome='unknown_after_server_reset',runtime_or_penalty_seconds=None,measured_runtime_seconds=None,censored=None,
    started=old['original_unknown']['started'],source=str(recovery/'started.json'),count_as_additional_budget_slot=False))
   assert step in rows and rows[step]['measurement']['measurement_attempt']==2
   assert rows[step]['measurement']==returned['measurement']
  committed=50+10*len(events);assert all(step in rows for step in range(1,committed+1))
  audits.append(dict(task=task,committed_points=committed,exported_points=len(rows),initial_points=50,
   committed_rounds=len(events),fresh_acquisition_measurements=fresh,committed_prefix_has_no_gaps=True,
   partial_event_missing_slots=[i for i in range(committed+1,max(rows)+1) if i not in rows],
   unknown_interrupted_attempts=1,recovery_measurement_separately_identified=True))
 def lines(values):return ''.join(json.dumps(x,default=json_default,allow_nan=False)+'\n' for x in values)
 (out/'points.jsonl').write_text(lines(points));(out/'attempts.jsonl').write_text(lines(sorted(attempts,key=lambda x:(x['task'],x['budget_step'],x['attempt']))))
 flat=[{k:(json.dumps(v) if k=='plan' else v) for k,v in x.items() if k!='raw_record'} for x in points]
 with (out/'points.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 reference=Path('/root/reports/query_convergence_800_20261123/completed_only/normalization_bounds.csv')
 manifest=dict(created_at=time.time(),tasks=audits,source_sha256=sources,
  files={p.name:sha(p) for p in out.iterdir() if p.is_file()},
  normalization_status='reference_and_formula_pending_confirmation',
  historical_reference_candidate=str(reference),historical_reference_sha256=sha(reference),
  historical_formula='clip((h-best_uncensored_runtime)/(h-l),0,1); task-specific fixed pooled bounds, slowest floor(20%) excluded only when choosing h',
  notes=['No SQL or inference issued by export. Production trajectories are unchanged.',
   'Censored penalties are preserved as raw scores, not represented as exact measured runtimes.',
   'Cached proposals count as budget slots and reuse measurements; they are not additional SQL measurements.',
   'Each original interrupted attempt remains unknown. Its explicit attempt-2 result supplies the same logical budget slot.',
   'Partial-event points may have gaps until the event is committed; no missing value is fabricated.',
   'Production persists every completed event and fresh per-item measurement. Rerun this exporter for a later snapshot.'])
 atomic(out/'manifest.json',manifest);atomic(OP/'pointwise/latest.json',dict(snapshot=str(out),created_at=manifest['created_at'],tasks=audits))
 print(json.dumps(dict(snapshot=str(out),tasks=audits)))
if __name__=='__main__':main()
