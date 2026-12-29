"""Restore only campaign infrastructure with checked ownership and memory admission."""
from pathlib import Path
import argparse,json,os,socket,subprocess,sys,time
R=Path(__file__).resolve().parents[2]
OP=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
from common import read,atomic,ticks,available,verify_pins,PY

def main():
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['query','peptide']);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=8);a=p.parse_args()
 c=verify_pins();assert socket.gethostname()==c['hosts']['LLMOptimizer3']['hostname']
 assert (R/'PAUSE').exists()
 assert available()>(24+1.2*a.count)*2**30
 records=[]
 for i in range(a.start,a.start+a.count):
  if a.kind=='query':
   assert 0<=i<48
   port=(23300+i) if i<24 else (27300+i-24)
   cmd=[PY,'-u','/root/data/cys/llmoptimizer_benchmark/tools/query_vae_service.py','--gpu',str(i%16),'--cpu',str((i+4)%28),'--port',str(port),'--token-file','/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/services/token','--native',c['domains']['query']['native'],'--memory-fraction','.02']
  else:
   assert 0<=i<4
   port=22860+i
   pred=Path(c['predecessor']);assert (pred/'STOP').exists()
   cmd=read(pred/'processes'/('peptide_service%d.json'%i))['command']
  receipt=OP/('%s%02d.json'%(a.kind,i))
  if receipt.exists():
   old=read(receipt)
   if ticks(old['pid'])==str(old['start_ticks']):records.append(old);continue
  with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',port))!=0,('unowned port',port)
  with (OP/('%s%02d.log'%(a.kind,i))).open('ab') as log:
   proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
  row=dict(pid=proc.pid,start_ticks=ticks(proc.pid),command=cmd,port=port,host='LLMOptimizer3',at=time.time())
  atomic(receipt,row);records.append(row)
 print(json.dumps(dict(kind=a.kind,count=len(records),ports=[x['port'] for x in records],available_gib=available()/2**30)))
if __name__=='__main__':main()
