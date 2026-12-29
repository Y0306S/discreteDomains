"""Broker outage, saturation and durable replay checks; no GPU or oracle calls."""
import concurrent.futures, json, sqlite3, sys, tempfile, threading, time, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
import qwen_inference_server as server
from qwen_inference_transport import digest,encoded,SharedInferenceError

class BrokerResume(unittest.TestCase):
 def body(self,index):
  b={'identity':{'model':'fixture'},'task':str(index),'rng':{'seed':1}}
  b['request_id']=digest(b);return b
 def config(self,p,replicas=None):
  return {'journal':str(p),'replicas':replicas or ['http://replica'],'identities':[{'model':'fixture'}]}
 def test_saturation_96_clients_and_durable_replay(self):
  with tempfile.TemporaryDirectory() as tmp:
   gate=threading.Event();calls=[]
   def http(url,body=None,timeout=None):
    if url.endswith('/health'):return {'ready':True,'identities':[{'model':'fixture'}],'adapter_verifications':[]}
    gate.wait(15);calls.append(body['request_id']);return {'request_id':body['request_id'],'started_at':time.time(),'text':'fixture'}
   with patch.object(server,'http_json',http):
    broker=server.Broker(self.config(Path(tmp)/'requests.sqlite'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=96) as pool:
     futures=[pool.submit(broker.generate,self.body(i)) for i in range(96)]
     deadline=time.monotonic()+10
     while broker.queue.qsize()<95 and time.monotonic()<deadline:time.sleep(.01)
     self.assertEqual(broker.queue.qsize(),95)
     gate.set();responses=[f.result(15) for f in futures]
    self.assertEqual(len(calls),96);self.assertEqual(len(set(calls)),96)
    replay=broker.generate(self.body(3));self.assertTrue(replay['replayed']);self.assertEqual(len(calls),96)
    # Restarting the broker reads the exact committed response, without generation.
    restarted=server.Broker(self.config(Path(tmp)/'requests.sqlite'))
    self.assertTrue(restarted.generate(self.body(3))['replayed']);self.assertEqual(len(calls),96)
 def test_unavailable_replica_does_not_consume_requests(self):
  with tempfile.TemporaryDirectory() as tmp:
   bad_down=threading.Event();bad_called=[]
   def http(url,body=None,timeout=None):
    if url.endswith('/health'):
     if url.startswith('http://bad') and bad_down.is_set():raise OSError('offline')
     return {'ready':True,'identities':[{'model':'fixture'}],'adapter_verifications':[]}
    if url.startswith('http://bad'):bad_called.append(body)
    return {'request_id':body['request_id'],'started_at':time.time(),'text':'fixture'}
   # Pause its worker before its first health check, while startup still verifies it.
   original_worker=server.Broker.worker
   def worker(broker,url):
    if url.startswith('http://bad'):bad_down.set()
    return original_worker(broker,url)
   with patch.object(server,'http_json',http),patch.object(server.Broker,'worker',worker):
    broker=server.Broker(self.config(Path(tmp)/'r.sqlite',['http://bad','http://good']))
    health=broker.health();self.assertTrue(health['ready']);self.assertFalse(health['replica_health'][0]['ready'])
    self.assertEqual(broker.generate(self.body(1))['text'],'fixture');self.assertEqual(bad_called,[])
 def test_inflight_failure_stays_explicit_until_operator_recovery(self):
  with tempfile.TemporaryDirectory() as tmp:
   def http(url,body=None,timeout=None):
    if url.endswith('/health'):return {'ready':True,'identities':[{'model':'fixture'}],'adapter_verifications':[]}
    raise OSError('connection refused')
   with patch.object(server,'http_json',http):
    broker=server.Broker(self.config(Path(tmp)/'r.sqlite'))
    with self.assertRaises(SharedInferenceError):broker.generate(self.body(9))
    with self.assertRaises(SharedInferenceError):broker.generate(self.body(9))
    self.assertEqual(broker.db.execute('select count(*) from requests where error is not null').fetchone()[0],1)

if __name__=='__main__':unittest.main(verbosity=2)
