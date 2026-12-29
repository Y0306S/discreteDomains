import sys,json,pickle,sqlite3,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
recipe=json.loads((ROOT/'rgpe/recipe.json').read_text());sys.path.insert(0,recipe['cpu_upstream'])
for p in sorted((ROOT/'dispatch').glob('*.failed.json')):
 task=p.name.split('.')[0];db=sqlite3.connect('file:'+str(ROOT/'rgpe/runs'/task/'runtime.sqlite')+'?mode=ro',uri=True)
 vals={k:pickle.loads(v) for k,v in db.execute('SELECT key,value FROM meta')};db.close();s=vals['state']
 print(json.dumps(dict(task=task,progress=s['progress'],pending=vals.get('pending') is not None,snapshot_bytes=len(s.get('rgpe_snapshot',b'')),fit=s.get('rgpe_fit_info'),constraint_fit=s.get('constraint_fit_info')),default=str),flush=True)
 if s.get('rgpe_snapshot'):
  v=pickle.loads(s['rgpe_snapshot']);target=pickle.loads(v['target_state']['model'])
  print('TARGET',task,repr(target.kernel), 'mean',target.mean_y_,'std',target.std_y_,'snapshot_data',v['target_state']['x'].shape,flush=True)
