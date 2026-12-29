"""Add independent frozen author replicas with bounded per-batch admission."""
from pathlib import Path
import os,json,socket,subprocess,time,argparse
R=Path(__file__).resolve().parents[2]
OP=Path(__file__).resolve().parent
SERVICE=Path('/root/data/cys/llmoptimizer_benchmark/tools/query_vae_service.py')
PYTHON='/root/data/cys/envs/bolt_clean_venv/bin/python'
NATIVE='/root/data/cys/logs/query_train800_author_fixed_20261004/native'
TOKEN='/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/services/token'
def atomic(path,v):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(path)
def ticks(pid):
 try:
  f=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split();return f[19] if f[0]!='Z' else None
 except OSError:return None
def available():
 p=Path('/sys/fs/cgroup');s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines())
 return int((p/'memory.max').read_text())-int((p/'memory.current').read_text())+int(s.get('inactive_file',0))
def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--count',type=int,default=8);a=p.parse_args()
 assert socket.gethostname()=='cs-0b2cd-18deb-server'
 assert a.start>=0 and a.start+a.count<=24
 # Preserve 24GiB for optimizer growth and general host headroom, and allow
 # 1.2GiB projected incremental host memory per admitted model process.
 assert available()>(24+a.count*1.2)*2**30,available()/2**30
 records=[]
 for i in range(a.start,a.start+a.count):
  path=OP/('replica%02d.json'%i);port=27300+i
  if path.exists():
   d=json.loads(path.read_text())
   if ticks(d['pid'])==str(d['start_ticks']):records.append(d);continue
  with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',port))!=0,port
  gpu=i%16;cpu=(i+4)%28
  command=[PYTHON,'-u',str(SERVICE),'--gpu',str(gpu),'--cpu',str(cpu),'--port',str(port),'--token-file',TOKEN,'--native',NATIVE,'--memory-fraction','.02']
  with (OP/('replica%02d.log'%i)).open('ab') as f:
   proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
  d=dict(pid=proc.pid,start_ticks=ticks(proc.pid),gpu=gpu,cpu=cpu,port=port,command=command,host='LLMOptimizer3',created_at=time.time())
  atomic(path,d);records.append(d)
 print(json.dumps(dict(launched=len(records),range=[a.start,a.start+a.count],available_gib=available()/2**30,pids=[x['pid'] for x in records])))
if __name__=='__main__':main()
