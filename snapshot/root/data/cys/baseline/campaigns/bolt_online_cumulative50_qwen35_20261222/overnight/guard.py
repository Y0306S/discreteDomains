#!/usr/bin/env python3
"""Adopt the existing controller and replace it only if it exits unexpectedly."""
import subprocess
import time
from common import *


def main():
    child = None
    with lock(OPS / 'guard.lock'):
        atomic(OPS / 'guard_process.json', dict(pid=os.getpid(), start_ticks=ticks(os.getpid()), at=time.time()))
        while not (OPS / 'PAUSE').exists():
            if child:
                child.poll()
            owner = read(OPS / 'process.json') if (OPS / 'process.json').exists() else {}
            if not alive(owner):
                with (OPS / 'logs/controller.log').open('a') as log:
                    child = subprocess.Popen([EVAL_PY, str(OPS / 'controller.py'), '--interval', '60'],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        env=process_env(), start_new_session=True, cwd=str(OPS))
                owner = dict(pid=child.pid, start_ticks=ticks(child.pid))
            atomic(OPS / 'guard_status.json', dict(status='active', controller=owner,
                checked_at=time.time(), next_due=time.time() + 60))
            time.sleep(60)
        atomic(OPS / 'guard_status.json', dict(status='paused', at=time.time()))


if __name__ == '__main__':
    main()
