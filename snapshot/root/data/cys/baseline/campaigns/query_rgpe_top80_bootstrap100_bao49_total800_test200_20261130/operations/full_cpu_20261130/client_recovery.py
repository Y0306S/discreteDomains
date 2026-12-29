"""Bounded recovery of a dead GP subprocess; replay fit with identical data and seed."""
import json,os,time
from pathlib import Path


def resilient_client(base,event_path):
 class Client(base):
  def __init__(self,task,cfg):
   self._task,self._cfg,self._last_fit=task,cfg,None
   super().__init__(task,cfg)

  def _dispose(self):
   for stream in [self.child.stdin,self.child.stdout]:
    try:stream.close()
    except (OSError,BrokenPipeError):pass
   try:self.child.wait(timeout=2)
   except __import__('subprocess').TimeoutExpired:
    self.child.terminate()
    try:self.child.wait(timeout=10)
    except __import__('subprocess').TimeoutExpired:self.child.kill();self.child.wait(timeout=10)

  def request(self,op,**values):
   needs_restore=False
   for attempt in range(3):
    try:
     if needs_restore:
      if self._last_fit is None:raise RuntimeError('Cannot restore GP without an acknowledged fit')
      super().request('fit',**self._last_fit)
      needs_restore=False
     result=super().request(op,**values)
     if op=='fit':self._last_fit=dict(values)
     return result
    except (RuntimeError,OSError,EOFError) as exc:
     transient=isinstance(exc,(OSError,EOFError)) or str(exc)=='Query RGPE: None'
     if not transient:raise
     try:code=self.child.wait(timeout=.2)
     except __import__('subprocess').TimeoutExpired:code=self.child.poll()
     event=dict(task=self._task,op=op,attempt=attempt+1,child_pid=self.child.pid,
      child_exit_code=code,error=repr(exc),at=time.time(),sql_calls=0,
      recovery='replay_acknowledged_fit_same_inputs_seed_then_identical_RPC' if attempt<2 else 'stop_after_three_failures')
     path=Path(event_path);path.parent.mkdir(parents=True,exist_ok=True)
     with path.open('a') as f:f.write(json.dumps(event)+'\n')
     self._dispose()
     if attempt==2:raise
     base.__init__(self,self._task,self._cfg)
     needs_restore=op!='fit'

  def close(self):
   try:super().close()
   except (OSError,BrokenPipeError):self._dispose()
 return Client
