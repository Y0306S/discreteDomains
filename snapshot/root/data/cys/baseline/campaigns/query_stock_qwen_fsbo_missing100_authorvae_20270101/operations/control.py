"""Start, inspect, pause or resume this experiment's independent Supervisor job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code')]
from query_protocol import atomic


def main(action):
    if action=='status':
        p=ROOT/'status.json'
        print(p.read_text() if p.exists() else '{"status":"not_started"}')
        return
    if action=='pause':
        (ROOT/'PAUSE').touch()
        print('Pause requested; in-flight generation/SQL drains to journal boundaries.')
        return
    if action=='resume':(ROOT/'PAUSE').unlink(missing_ok=True)
    elif (ROOT/'PAUSE').exists():raise RuntimeError('Paused; use resume explicitly')
    from run import verify
    verify()
    vendor=ROOT/'operations/vendor'
    env=dict(os.environ,PYTHONPATH=str(vendor)+os.pathsep+str(ROOT/'query_deps'),
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    probe=subprocess.run([sys.executable,'-c','import supervisor'],env=env,capture_output=True)
    if probe.returncode:raise RuntimeError('Install supervisor==4.3.0 in operations/vendor or this Python environment')
    config=ROOT/'services/supervisord.conf'
    config.write_text(f'''[unix_http_server]
file=/tmp/query-stock-recovery-20270101.sock
chmod=0700
[supervisord]
logfile={ROOT}/logs/supervisord.log
logfile_maxbytes=5MB
logfile_backups=3
pidfile={ROOT}/services/supervisord.pid
childlogdir={ROOT}/logs
umask=0077
[rpcinterface:supervisor]
supervisor.rpcinterface_factory=supervisor.rpcinterface:make_main_rpcinterface
[supervisorctl]
serverurl=unix:///tmp/query-stock-recovery-20270101.sock
[program:query_stock_recovery]
command={sys.executable} -u -B {ROOT}/operations/controller.py
directory={ROOT}
autostart=true
autorestart=unexpected
startsecs=1
startretries=999
exitcodes=0
stopsignal=TERM
stopwaitsecs=30
redirect_stderr=true
stdout_logfile={ROOT}/logs/controller.log
stdout_logfile_maxbytes=5MB
stdout_logfile_backups=3
''')
    ctl=[sys.executable,'-m','supervisor.supervisorctl','-c',str(config)]
    state=subprocess.run(ctl+['status'],env=env,capture_output=True,text=True)
    if state.returncode not in [0,3]:
        subprocess.run([sys.executable,'-m','supervisor.supervisord','-c',str(config)],env=env,check=True)
    else:
        subprocess.run(ctl+['start','query_stock_recovery'],env=env,check=False)
    print('Supervisor enabled. Inspect status.json and logs/controller.log for readiness.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['start','status','pause','resume'])
    main(p.parse_args().action)
