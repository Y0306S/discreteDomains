from pathlib import Path
import json,os,signal,sys,time
r=Path(__file__).resolve().parents[2]
host=sys.argv[1]
assert (r/'PAUSE').exists()
d=json.loads((r/'dispatch'/(host+'.json')).read_text());assert not d.get('live'),d
names=[host+'_queue']+(['scheduler'] if host=='Controller' else [])
def ticks(pid):
 try:
  f=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
  return f[19] if f[0]!='Z' else None
 except FileNotFoundError:return None
for name in names:
 p=json.loads((r/'processes'/(name+'.json')).read_text())
 if ticks(p['pid'])==str(p['start_ticks']):
  cmd=Path('/proc',str(p['pid']),'cmdline').read_bytes().decode().split(chr(0))
  assert str(r/'code'/('scheduler.py' if name=='scheduler' else 'host.py')) in cmd
  os.kill(p['pid'],signal.SIGTERM)
for name in names:
 p=json.loads((r/'processes'/(name+'.json')).read_text())
 for i in range(15):
  if ticks(p['pid'])!=str(p['start_ticks']):break
  time.sleep(1)
 assert ticks(p['pid'])!=str(p['start_ticks']),p
print(host,'idle processes stopped')
