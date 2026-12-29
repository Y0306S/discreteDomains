from pathlib import Path
from collections import Counter
import json,hashlib,sqlite3,sys,time,urllib.request
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from campaign_io import verify_campaign,canonical
released=json.loads((OUT/'task_release.json').read_text());checks=[];counts=Counter();new_results=[];issues=[]
for rec in released['tasks']:
 path=ROOT/'results/semanticopt'/(rec['task']+'.sqlite')
 with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=30) as db:
  db.execute('BEGIN');prefix=list(db.execute('select attempt,payload from rounds where attempt<=? order by attempt',(rec['committed_rounds'],)))
  ok=hashlib.sha256(canonical(prefix).encode()).hexdigest()==rec['committed_prefix_sha256'];assert ok,path
  rows=list(db.execute('select attempt,payload from rounds where attempt>? order by attempt',(rec['committed_rounds'],)))
  state={k:json.loads(v) for k,v in db.execute("select key,value from state where key in ('paused','evaluation_started','evaluation_result','round_limit')")}
  counts['preserved_prefixes']+=ok;counts['new_evaluations']+=len(rows)
  counts['oracle_active']+=bool(state.get('evaluation_started') and not state.get('evaluation_result'))
  if state.get('paused') and state['paused'].get('kind')!='operator_round_limit':issues.append({'task':rec['task'],'pause':state['paused']})
  for attempt,payload in rows:
   r=json.loads(payload);new_results.append({'task':rec['task'],'attempt':attempt,'status':r['status'],'objective':r['evaluation'].get('objective')})
with sqlite3.connect(f'file:{ROOT}/services/requests.sqlite?mode=ro',uri=True,timeout=30) as db:
 counts['inference_errors']=db.execute('select count(*) from requests where error is not null').fetchone()[0]
 counts['inference_responses']=db.execute('select count(*) from requests where response is not null').fetchone()[0]
health=json.load(urllib.request.urlopen('http://127.0.0.1:19020/health',timeout=20))
report={'at':time.time(),'identity':verify_campaign(ROOT),'counts':dict(counts),'infrastructure_pauses':issues,'health':{'ready':health['ready'],'replicas':health['replicas'],'ready_replicas':sum(bool(h.get('ready')) for h in health['replica_health']),'busy_replicas':sum(bool(h.get('busy')) for h in health['replica_health']),'queued':health['queued']},'new_results':new_results}
(OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
