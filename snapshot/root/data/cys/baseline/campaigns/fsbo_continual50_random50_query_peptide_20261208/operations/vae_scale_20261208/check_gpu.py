from pathlib import Path
import json,urllib.request,concurrent.futures,time,os
OP=Path(__file__).resolve().parent
def one(p):
 d=json.loads(p.read_text())
 try:
  h=json.load(urllib.request.urlopen('http://127.0.0.1:%d/health'%d['port'],timeout=2))
  assert h['checkpoint_sha256']=='83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1'
  assert h['status']=='ready' and h['pid']==d['pid']
  return dict(port=d['port'],ready=True,pid=d['pid'],errors=h['errors'])
 except Exception as e:return dict(port=d['port'],ready=False,error=str(e),log=p.with_suffix('.log').read_text()[-250:] if p.with_suffix('.log').exists() else '')
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:rows=list(ex.map(one,sorted(OP.glob('replica??.json'))))
p=Path('/sys/fs/cgroup');s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines());available=int((p/'memory.max').read_text())-int((p/'memory.current').read_text())+int(s.get('inactive_file',0))
report=dict(at=time.time(),ready=sum(x['ready'] for x in rows),count=len(rows),available_gib=available/2**30,rows=rows)
print(json.dumps({k:v for k,v in report.items() if k!='rows'}));(OP/'gpu_health.json').write_text(json.dumps(report,indent=2)+'\n')
