"""Restart the two retained disposable RAM clones after owner checks."""
from pathlib import Path
import json,shlex,socket,subprocess,sys,time,shutil
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'))
from common import read,atomic,verify_pins
c=verify_pins();host='LLMOptimizer3';assert socket.gethostname()==c['hosts'][host]['hostname'];assert (R/'PAUSE').exists()
for i in range(2):
 d=read(R/'infrastructure'/('%s.w%02d.json'%(host,i)));pg=Path(d['pgdata'])
 assert str(pg).startswith('/dev/shm/fsbo_continual50_20261208/LLMOptimizer3/')
 with socket.socket() as s:assert s.connect_ex(('127.0.0.1',d['port']))!=0
 pid=int((pg/'postmaster.pid').read_text().splitlines()[0]);assert not Path('/proc',str(pid)).exists(),('PID collision',pid)
 dest=OP/('postgres_w%02d_before'%i);dest.mkdir(exist_ok=True)
 for name in ['postmaster.pid','postmaster.opts','campaign.log']:
  if not (dest/name).exists():shutil.copy2(pg/name,dest/name)
 cmd=shlex.split((pg/'postmaster.opts').read_text());assert cmd[1:3]==['-D',str(pg)]
 # pg_ctl validates stale pid/socket state and performs crash recovery itself.
 launch=['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-c',','.join(map(str,d['cpus'])),'/root/data/cys/envs/pg16/bin/pg_ctl','-D',str(pg),'-l',str(pg/'campaign.log'),'-o',shlex.join(cmd[3:]),'-w','-t','120','start']
 p=subprocess.run(launch,capture_output=True,text=True,timeout=150)
 atomic(OP/('postgres_w%02d_restart.json'%i),dict(command=launch,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,at=time.time()))
 print(json.dumps(dict(slot=i,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)),flush=True);assert p.returncode==0
