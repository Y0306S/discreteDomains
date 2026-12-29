"""Replace only the idle legacy handoff supervisor, retaining all running jobs."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
host = sys.argv[1]
settings = json.loads((ROOT / 'settings.json').read_text())
assert socket.gethostname() == settings['cpu_pools'][host]['hostname']
record = ROOT / f'services/released_cpu_handoff.{host}.json'
old = json.loads(record.read_text())
assert old['state'] == 'waiting' and not old.get('workers')
pid = old['supervisor_pid']
proc = Path(f'/proc/{pid}')
cmd = (proc / 'cmdline').read_bytes().split(b'\0')
assert str(ROOT / 'services/released_cpu_handoff.py').encode() in cmd
assert host.encode() in cmd
os.kill(pid, signal.SIGTERM)
for _ in range(50):
    if not proc.exists() or (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0] == 'Z':
        break
    time.sleep(.1)
else:
    raise RuntimeError('Legacy supervisor did not exit')
with (ROOT / f'logs/released_cpu_handoff.{host}.log').open('a') as log:
    child = subprocess.Popen([settings['worker_python'], '-u',
        str(ROOT / 'services/released_cpu_handoff.py'), '--host', host],
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
value = dict(pid=child.pid, host=host, started=time.time(), replaced_supervisor=pid,
             trigger='each individual source worker finishes successfully')
(ROOT / f'services/released_cpu_handoff.{host}.process.json').write_text(json.dumps(value, indent=2)+'\n')
print(json.dumps(value))
