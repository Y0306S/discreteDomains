"""Audit a completed safe drain, clear reviewed pauses, restart both hosts."""
import json
import pathlib
import pickle
import shlex
import sqlite3
import subprocess
import sys
import time

OUT = pathlib.Path(__file__).resolve().parent
OP = OUT.parent
ROOT = OP.parents[1]
sys.path[:0] = [str(ROOT), str(OP)]
from common import *
import fleet


def main():
    assert (ROOT / 'PAUSE').exists() and (OP / 'STOP').exists()
    staged = load(OUT / 'staging_complete.json')
    assert set(staged['tasks']) == {'CEB_10A65', 'CEB_11A6'}
    assert load(OUT / 'tests.json')['passed'] == 6
    fleet.policy()
    verify_files()
    for host in ['LLMOptimizer4', 'LLMOptimizer5']:
        code = """import pathlib,json
p=pathlib.Path(%r)
def alive(r):
 try:
  fields=pathlib.Path('/proc/%%s/stat'%%r['pid']).read_text().split()
  return fields[2]!='Z' and fields[21]==str(r['start_ticks'])
 except (OSError,KeyError):return False
records=[json.loads(f.read_text()) for f in (p/'processes').glob('worker*.json')]
records+=[json.loads((p/'controller.json').read_text())]
assert not any(alive(r) for r in records),'Drain still active'
print('drained')
""" % str(OP / host)
        subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', host,
                        'python3 -c ' + shlex.quote(code)], check=True)
    statuses = {}
    for path in (ROOT / 'runs').glob('*/runtime.sqlite'):
        with sqlite3.connect('file:' + str(path) + '?mode=ro', uri=True) as db:
            for key, raw in db.execute("SELECT key,value FROM kv WHERE key LIKE 'measurement/%'"):
                status = pickle.loads(raw)['status']
                assert status in ['complete', 'safe_failed'], (str(path), key, status)
                statuses[status] = statuses.get(status, 0) + 1
    atomic(OUT / 'drain_audit.json', dict(measurement_statuses=statuses, at=time.time()))
    for task in staged['tasks']:
        src = ROOT / 'task_pauses' / (task + '.json')
        if src.exists():
            src.replace(OUT / (task + '_resolved_pause.json'))
    (ROOT / 'PAUSE').unlink()
    (OP / 'STOP').unlink()
    for host in ['LLMOptimizer4', 'LLMOptimizer5']:
        command = ('nohup ' + shlex.quote(PYTHON) + ' -u ' + shlex.quote(str(OP / 'fleet.py')) +
                   ' supervise --host ' + host + ' >> ' + shlex.quote(str(OP / host / 'logs' / 'supervisor_random_fallback.log')) +
                   ' 2>&1 < /dev/null &')
        subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', host, command], check=True)
    atomic(OUT / 'resume_requested.json', dict(hosts=['LLMOptimizer4', 'LLMOptimizer5'],
                                             policy_sha256=sha(OUT / 'policy.json'), at=time.time()))


if __name__ == '__main__':
    main()
