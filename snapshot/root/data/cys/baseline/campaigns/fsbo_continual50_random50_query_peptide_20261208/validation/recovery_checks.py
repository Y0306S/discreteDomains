"""Failure injection for oracle receipts, inference failover, and child cleanup."""
import json,sys,tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import atomic,read
from query_random_init import recover_receipt
from campaign_query_vae import QueryVAEBackend
from worker import Models
checks={}
with tempfile.TemporaryDirectory() as td:
 p=Path(td);identity=dict(task='test',pool='fixed');marker=dict(identity=identity,index=0,plan=[1,2])
 atomic(p/'oracle_unknown.json',marker)
 try:recover_receipt(p,identity)
 except RuntimeError:pass
 else:raise AssertionError('ambiguous SQL was permitted')
 atomic(p/'item00.json',dict(identity=identity,plan=[7,8]))
 try:recover_receipt(p,identity)
 except RuntimeError:pass
 else:raise AssertionError('mismatched receipt accepted')
 atomic(p/'item00.json',dict(identity=identity,plan=[1,2]))
 recover_receipt(p,identity);assert not (p/'oracle_unknown.json').exists()
 checks['ambiguous_sql_holds_matching_returned_receipt_recovers']=True
 calls=[]
 manifest=p/'pool.json';token=p/'token';token.write_text('test')
 atomic(manifest,dict(domain='ceb_query_runtime',token_file=str(token),workers=[dict(url='http://a'),dict(url='http://b')]))
 class Reply:
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def read(self):return b'{"rows":[{"plan":[1,2]}]}'
 def response(request,timeout):
  calls.append((request.full_url,json.loads(request.data)))
  if len(calls)==1:raise TimeoutError('injected')
  return Reply()
 client=QueryVAEBackend(str(manifest),'test',[1,2])
 with patch('urllib.request.urlopen',side_effect=response):
  rows=client.decode([[0.]*64],seed=42)
 assert len(calls)==2 and calls[0][0]!=calls[1][0] and calls[0][1]==calls[1][1]
 assert len(rows)==1 and rows[0]['inference_seed']==42
 checks['inference_failover_preserves_payload_and_seed']=True
 calls.clear()
 with patch('urllib.request.urlopen',side_effect=TimeoutError('injected')) as mock:
  try:client.decode([[0.]*64],seed=42)
  except RuntimeError:pass
  else:raise AssertionError('unbounded or fabricated inference')
  assert mock.call_count==2
 checks['inference_retries_bounded_to_two']=True
 class Pipe:
  def close(self):raise BrokenPipeError()
 class Child:
  stdin=stdout=Pipe()
  def __init__(self):self.waits=0;self.killed=False
  def poll(self):return None
  def terminate(self):pass
  def kill(self):self.killed=True
  def wait(self,timeout=None):
   self.waits+=1
   if timeout is not None:raise subprocess.TimeoutExpired('child',timeout)
 model=Models.__new__(Models);model.p=Child();model.send=lambda *args:None
 try:
  try:raise RuntimeError('original inference failure')
  finally:model.close()
 except RuntimeError as exc:assert str(exc)=='original inference failure'
 assert model.p.killed
 checks['child_cleanup_retains_original_failure']=True
atomic(r/'validation/recovery_checks.json',dict(passed=True,checks=checks))
print(json.dumps(checks))
