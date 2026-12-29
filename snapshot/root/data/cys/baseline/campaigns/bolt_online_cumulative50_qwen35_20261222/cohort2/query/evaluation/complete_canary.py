import json,pickle,sqlite3,time
from pathlib import Path
from runtime import R,atomic,read,sha,ticks
r=read(R/'processes/canary.json');marker=R/'worker_pauses'/r['task'];marker.parent.mkdir(exist_ok=True);marker.touch(exist_ok=True)
while ticks(r['pid'])==r['start_ticks']:
 try:
  if Path(f'/proc/{r["pid"]}/stat').read_text().rsplit(')',1)[1].split()[0]=='Z':break
 except FileNotFoundError:break
 time.sleep(3)
p=R/'runs'/r['task']/'runtime.sqlite'
with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
 values={k:pickle.loads(v) for k,v in db.execute('SELECT key,value FROM kv')}
s=values['lolbo_state'];assert len(s['rounds'])==1 and len(s['rows'])==60
measurements={k:v for k,v in values.items() if k.startswith('measurement/')};assert len(measurements)==30 and all(v['status']=='complete' for v in measurements.values())
atomic(R/'operations/canary.json',dict(task=r['task'],success=True,warm_new=20,bolt_new=10,rounds=1,rows=60,measurement_sha256={k:__import__('hashlib').sha256(pickle.dumps(v,protocol=4)).hexdigest() for k,v in measurements.items()},will_resume_same_journal=True,at=time.time()))
marker.unlink();print('Canary passed, same task journal released for remaining74rounds',flush=True)
