#!/usr/bin/env python3
"""Resume prepared uploads with independent lanes and a useful-progress watchdog.

Runs only explicitly configured commands. Private SDK diagnostics stay in mode
0600 logs; status contains process identity, counters and exit codes only.
Never deletes caches or signals a process without checking its start time.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] != 'Z':
            return dict(pid=pid, start_ticks=fields[19], host=socket.gethostname())
    except OSError:
        pass
    return None


def alive(record):
    return bool(record and identity(record['pid']) == record)


def stop_owned(record):
    # All children have their own session. Check identity before each signal.
    if alive(record):
        os.killpg(record['pid'], signal.SIGTERM)
        for _ in range(10):
            if not alive(record):
                return
            time.sleep(1)
        if alive(record):
            os.killpg(record['pid'], signal.SIGKILL)


def verified(job):
    receipt = read(job['receipt'])
    if job['kind'] == 'model':
        return any(x.get('verified') and x.get('id') == job['model_id']
                   and x.get('repo_id') == job['repo_id']
                   for x in (receipt or []))
    index = Path(job['stage'])/'results-index.json'
    return bool(receipt and receipt.get('verified') and
                receipt.get('repo_id') == job['repo_id'] and
                receipt.get('prefix', '') == job.get('prefix', '') and
                receipt.get('index_sha256') == hashlib.sha256(index.read_bytes()).hexdigest())


def progress(job, log):
    """Count completed SDK work; repeated progress printing is not progress."""
    hashed = uploaded = committed = 0
    cache = Path(job.get('cache', str(Path(job['stage'])/'.cache/huggingface/upload')))
    for path in cache.rglob('*.metadata'):
        try:
            lines = path.read_text().splitlines()
            hashed += int(len(lines) > 3 and bool(lines[3]))
            uploaded += int(len(lines) > 6 and lines[6] == '1')
            committed += int(len(lines) > 7 and lines[7] == '1')
        except OSError:
            pass
    payload = ''
    try:
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size-100000))
            for line in stream.read().decode(errors='replace').splitlines():
                if re.fullmatch(r'VERIFIED PAYLOAD \d+/\d+ files', line):
                    payload = line
    except OSError:
        pass
    return [hashed, uploaded, committed, payload]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = read(args.config)
    root = Path(config['state']); root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    lock = (root/'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(root/'status.json', {})
    # Reattach no children implicitly: stop only the previous supervisor's
    # recorded children on this host before taking over their resumable work.
    for state in previous.get('jobs', {}).values():
        if state.get('process', {}).get('host') == socket.gethostname():
            stop_owned(state['process'])
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    env = dict(os.environ, **config.get('env', {}))
    jobs = config['jobs']
    states = {j['id']: dict(state='pending', attempts=0, next_attempt=0) for j in jobs}
    running = {}
    me = identity(os.getpid())
    write(root/'process.json', me)
    try:
        while not stopped:
            now = time.time()
            for job in jobs:
                name = job['id']; state = states[name]
                if name in running:
                    child, log = running[name]
                    code = child.poll()
                    signature = progress(job, log)
                    # An old payload-verification line can scroll out of a
                    # busy error log. That disappearance is not useful work.
                    if not signature[3] and state.get('progress'):
                        signature[3] = state['progress'][3]
                    if signature != state.get('progress'):
                        state.update(progress=signature, last_progress=now)
                    if code is None and now-state['last_progress'] > config.get('stall_seconds', 1800):
                        stop_owned(state['process']); code = child.wait()
                        state['last_failure'] = 'no_completed_work_within_stall_window'
                    if code is not None:
                        running.pop(name)
                        state.update(returncode=code, finished_at=now)
                        if verified(job):
                            state['state'] = 'verified'
                        else:
                            state.update(state='retry_wait', next_attempt=now+min(900, 60*2**min(state['attempts']-1, 4)))
                            if code == 0:
                                state['last_failure'] = 'missing_matching_verified_receipt'
                    continue
                if state['state'] == 'verified':
                    continue
                if verified(job):
                    state['state'] = 'verified'; continue
                busy = {j['lane'] for j in jobs if j['id'] in running}
                if job['lane'] in busy or now < state['next_attempt']:
                    continue
                log = root/(name+'.log')
                fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, 'a') as stream:
                    stream.write(f'\nSUPERVISOR ATTEMPT {state["attempts"]+1} AT {now}\n'); stream.flush()
                    child = subprocess.Popen(job['command'], env=env, cwd=config['cwd'],
                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                        start_new_session=True)
                running[name] = (child, log)
                state.update(state='uploading', attempts=state['attempts']+1,
                    process=identity(child.pid), started_at=now, last_progress=now,
                    progress=progress(job, log))
            complete = all(s['state'] == 'verified' for s in states.values())
            write(root/'status.json', dict(at=time.time(), process=me,
                state='complete' if complete else 'uploading', jobs=states))
            if complete:
                return
            time.sleep(config.get('poll_seconds', 15))
    finally:
        for name, (child, _) in running.items():
            stop_owned(states[name]['process']); child.wait()
        if stopped:
            write(root/'status.json', dict(at=time.time(), process=me, state='stopped', jobs=states))


if __name__ == '__main__':
    main()
