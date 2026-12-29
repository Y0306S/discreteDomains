from pathlib import Path
import sys,json,sqlite3,hashlib,base64,collections,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from ConfigSpace import Configuration
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
from campaign_io import verify_campaign
verified_identity=verify_campaign(ROOT)
space=cs_from_spec(json.loads((ROOT/'assets/schema.json').read_text()))
split=json.loads((ROOT/'assets/test200.json').read_text())
heldout=set(split['test']);assert len(heldout)==200 and not heldout&set(split['train'])
violations=[];starts={};counters=collections.Counter();repairs=collections.Counter();families=collections.Counter()
for p in (ROOT/'starts').glob('*.sqlite'):
 with sqlite3.connect(f'file:{p}?mode=ro',uri=True,timeout=30) as db:
  db.execute('BEGIN');rows=[json.loads(x) for x, in db.execute('SELECT payload FROM rounds ORDER BY attempt')];state={k:json.loads(v) for k,v in db.execute('SELECT key,value FROM state')}
 if p.stem not in heldout:violations.append([p.stem,'not_heldout'])
 if [r['index'] for r in rows]!=list(range(1,len(rows)+1)) or len(rows)>10:violations.append([p.stem,'start_budget'])
 if state.get('completion') and len(rows)!=10:violations.append([p.stem,'start_completion'])
 starts[p.stem]=rows
 for row in rows:
  Configuration(space,values=row['config']);counters['generated_starts']+=1;families['starts.'+row['config']['optimizer_family']]+=1
  repairs['bolt_fields_repaired']+=len(row.get('repair',{}).get('repairs',{}))
for method in ['bolt','semanticopt']:
 for p in (ROOT/'results'/method).glob('*.sqlite'):
  with sqlite3.connect(f'file:{p}?mode=ro',uri=True,timeout=30) as db:
   db.execute('BEGIN');rows=[json.loads(x) for x, in db.execute('SELECT payload FROM rounds ORDER BY attempt')];state={k:json.loads(v) for k,v in db.execute('SELECT key,value FROM state')}
  if p.stem not in heldout:violations.append([method,p.stem,'not_heldout'])
  if state['identity']['campaign']!=verified_identity:violations.append([method,p.stem,'identity'])
  saved=state.get('snapshot',{}).get('optimizer',{})
  if method=='bolt' and (p.stem not in starts or len(starts[p.stem])<10):
   with sqlite3.connect(ROOT/'starts'/(p.stem+'.sqlite')) as initdb:
    starts[p.stem]=[json.loads(x) for x, in initdb.execute('SELECT payload FROM rounds ORDER BY attempt')]
  if method=='bolt' and saved:
   blob=base64.b64decode(saved['checkpoint'],validate=True)
   if hashlib.sha256(blob).hexdigest()!=saved['sha256']:violations.append([method,p.stem,'checkpoint_digest'])
   counters['verified_bolt_checkpoint_digests']+=1
  for row in rows:
   config=row['config'];Configuration(space,values=config);counters[method+'_configs']+=1;families[method+'.'+config['optimizer_family']]+=1
   if method=='bolt' and row['attempt']<=10 and config!=starts[p.stem][row['attempt']-1]['config']:violations.append([method,p.stem,'initial_config_mismatch'])
   if method=='semanticopt' and row['attempt']<=5 and config!=saved['semantic_initial'][row['attempt']-1]['config']:violations.append([method,p.stem,'initial_config_mismatch'])
   for decision in row['decisions']:
    repairs[method+'_fields_repaired']+=len(decision.get('repairs',{}))
  calls=state.get('snapshot',{}).get('extractor_calls',0)
  counters[method+'_extractor_calls']+=calls
  if calls>100:violations.append([method,p.stem,'extractor_budget'])
result=dict(at=time.time(),status='passed' if not violations else 'failed',counts=dict(counters),repairs=dict(repairs),families=dict(families),violations=violations,identity=verified_identity)
(Path(__file__).parent/'config_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
