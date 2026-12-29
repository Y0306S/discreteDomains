#!/usr/bin/env python3
"""Replace exited campaign workers, without touching active evaluations."""
import collections
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RUNNER = HERE / 'run_bolt_taskset_evaluation.py'
TASKS = json.loads((HERE / 'tasks.json').read_text())


def main():
    lock = (HERE / 'bolt_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    launches = collections.defaultdict(list)
    children = []
    while True:
        children[:] = [child for child in children if child.poll() is None]
        complete = 0
        for task in TASKS:
            path = HERE / 'results/bolt' / (task + '.sqlite')
            if not path.exists():
                continue
            try:
                with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
                    complete += bool(db.execute("SELECT 1 FROM state WHERE key='completion'").fetchone())
            except sqlite3.OperationalError:
                # A new worker may still be creating its initial tables.
                continue
        if complete == len(TASKS):
            print(json.dumps(dict(status='complete', tasks=complete)), flush=True)
            return
        alive = set()
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                argv = (proc / 'cmdline').read_bytes().decode().split('\0')
                if str(RUNNER) in argv and '--worker-index' in argv:
                    alive.add(int(argv[argv.index('--worker-index') + 1]))
            except (OSError, UnicodeError, ValueError):
                continue
        for index in sorted(set(range(50)) - alive):
            now = time.time()
            launches[index] = [t for t in launches[index] if now - t < 600]
            if len(launches[index]) >= 3:
                continue
            with (HERE / 'logs' / f'bolt_worker_{index:02d}.log').open('a') as log:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
                child = subprocess.Popen([sys.executable, str(RUNNER), '--workers', '50',
                    '--trials', '100', '--worker-index', str(index)], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            children.append(child)
            launches[index].append(now)
            print(json.dumps(dict(status='restarted', worker=index, pid=child.pid, at=now)), flush=True)
        time.sleep(30)


if __name__ == '__main__':
    main()
