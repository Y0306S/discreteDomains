"""Explicitly release only inference pauses whose oracle evaluation never started."""
from pathlib import Path
import hashlib,json,sqlite3,sys,time
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from campaign_io import TaskStore,verify_campaign,canonical
signature=verify_campaign(ROOT);released=[]
for record in json.loads((OUT/'paused_before.json').read_text()):
 path=ROOT/'results/semanticopt'/(record['task']+'.sqlite')
 store=TaskStore(path,dict(campaign=signature,task_id=record['task'],method='semanticopt',seed=1))
 try:
  paused=store.get('paused');assert paused==record['state']['paused']
  assert paused.get('kind')!='operator_round_limit'
  assert any(x in paused['error'] for x in ['Full:','Connection refused','RemoteDisconnected'])
  assert not store.get('evaluation_started') and not store.get('evaluation_result') and not store.get('pending')
  assert not store.get('completion') and not store.get('round_limit')
  rows=list(store.db.execute('select attempt,payload from rounds order by attempt'));assert len(rows)<80
  before_state=dict(store.db.execute('select key,value from state'))
  row_hash=hashlib.sha256(canonical(rows).encode()).hexdigest()
  backup=sqlite3.connect(OUT/('semanticopt.'+record['task']+'.before.sqlite'));store.db.backup(backup);backup.close()
  event={'at':time.time(),'reason':'User requested SemanticOPT resume after inference service repair','old_pause':paused,'committed_rounds':len(rows),'committed_prefix_sha256':row_hash,'oracle_started':False,'oracle_reevaluated':False}
  history=store.get('inference_resume_events',[])+[event]
  with store.db:
   store.db.execute('INSERT OR REPLACE INTO state VALUES (?,?)',('inference_resume_events',canonical(history)))
   store.db.execute("DELETE FROM state WHERE key='paused'")
  after_state=dict(store.db.execute('select key,value from state'))
  assert {k:v for k,v in before_state.items() if k not in ['paused','inference_resume_events']}=={k:v for k,v in after_state.items() if k!='inference_resume_events'}
  assert hashlib.sha256(canonical(list(store.db.execute('select attempt,payload from rounds order by attempt'))).encode()).hexdigest()==row_hash
  released.append({'task':record['task'],**event})
 finally:store.close()
(OUT/'task_release.json').write_text(json.dumps({'at':time.time(),'released':len(released),'tasks':released},indent=2))
print('Released inference pauses:',len(released))
