"""Explicit second measurement of one interrupted call; never infer its old result."""
from pathlib import Path
import argparse,json,os,socket,sys,time,shutil
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent/'remeasure'
sys.path.insert(0,str(R/'code'))
from common import read,atomic,save,load,sha,ticks,lock,verify_pins,configure

def main():
 p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--slot',type=int,required=True);a=p.parse_args()
 assert (a.task,a.slot) in [('CEB_2A34',0),('CEB_8A237',1)]
 c=verify_pins();host='LLMOptimizer3';assert socket.gethostname()==c['hosts'][host]['hostname']
 configure(c['hosts'][host]['groups'][a.slot])
 from query_fsbo_eval import peptide_turbo,query
 recipepath=R/'query/group2/recipe.json';recipe=read(recipepath);peptide_turbo(recipe)
 from query_plan_codec import canonical_context
 from worker import query_measurement
 import psycopg
 directory=R/'query/group2/runs'/a.task;dest=OP/a.task;dest.mkdir(parents=True,exist_ok=True)
 with lock(R/'locks'/('query_'+a.task+'.lock')):
  assert (directory/'failed.json').exists() and not (directory/'complete.json').exists()
  assert not (R/'query/group2/claims'/a.task).exists()
  old=read(directory/'process.json');assert old['host']==host and ticks(old['pid'])!=str(old['start_ticks'])
  unknown=read(directory/'oracle_unknown.json');pending=load(directory/'pending.pkl');state=load(directory/'state.pkl')
  assert unknown['identity']==pending['identity']==state['identity']
  assert unknown['identity']['recipe_sha256']==sha(recipepath)
  assert pending['event']==unknown['event']==state['rounds']+1
  assert pending['candidates'][unknown['item']]==unknown['candidate']
  receipt=directory/('event%d.item%d.pkl'%(unknown['event'],unknown['item']))
  assert not receipt.exists()
  # A second crash remains unknown and requires another explicit audit.
  assert not (dest/'started.json').exists(),'Remeasurement already started: inspect its receipt; do not repeat.'
  db=read(R/'infrastructure'/('%s.w%02d.json'%(host,a.slot)))
  dispatch=read(R/'dispatch'/(host+'.json'));assert not dispatch['live']
  with psycopg.connect(host='127.0.0.1',port=db['port'],dbname='imdb',user='imdb',password='imdb',autocommit=True) as conn:
   assert conn.execute("SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid() AND state='active'").fetchone()[0]==0
  os.environ.update(DB_HOST='127.0.0.1',DB_PORT=str(db['port']),DB_NAME='imdb',DB_USER='imdb',DB_PASSWORD='imdb')
  context,_,_=canonical_context(Path(c['domains']['query']['native']),a.task)
  pool=read(R/'query/random_initialization'/a.task/'complete.json')
  oracle=query.RuntimeOracle(context,max(x['runtime'] for x in pool['rows']))
  for name in ['oracle_unknown.json','failed.json','pending.pkl','state.pkl']:
   shutil.copy2(directory/name,dest/name)
  started=dict(task=a.task,event=unknown['event'],item=unknown['item'],measurement_attempt=2,
   original_attempt_outcome='unknown_after_server_reset',original_unknown=unknown,
   original_state_sha256=sha(directory/'state.pkl'),timeout_seconds=50.,host=host,db_port=db['port'],started=time.time())
  atomic(dest/'started.json',started)
  result=query_measurement(oracle,unknown['candidate']['plan'],50.)
  result=dict(result,measurement_attempt=2,original_attempt_outcome='unknown_after_server_reset',recovery_audit=str(dest/'started.json'))
  row=dict(unknown['candidate'],score=-float(result['runtime']),runtime=float(result['runtime']),censored=bool(result['censored']),feasible=not result['censored'],measurement=result,cached=False,phase='acquisition')
  save(dest/'new_measurement.pkl',row)
  assert sha(directory/'state.pkl')==started['original_state_sha256']
  save(receipt,row)
  atomic(dest/'returned.json',dict(started,finished=time.time(),measurement=result,receipt=str(receipt),receipt_sha256=sha(receipt)))
  # Standard worker recovery validates this receipt and consumes the original
  # marker. Keep the old unknown attempt in the audit rather than inventing it.
  (directory/'failed.json').rename(dest/'released_failed.json')
  print(json.dumps(dict(task=a.task,status='remeasured_and_released',measurement=result)),flush=True)
if __name__=='__main__':main()
