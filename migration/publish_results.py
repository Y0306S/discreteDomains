#!/usr/bin/env python3
"""Run result capture followed by verified dataset publication."""
import argparse
import ctypes
import datetime
import fcntl
import os
from pathlib import Path
import select
import platform
import subprocess
import sys

from hf_models import write_json
from model_catalog import REPO


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, 'pidfd_open'):
        fd = libc.pidfd_open(pid, 0)
    elif platform.machine() in {'x86_64', 'aarch64'}:
        fd = libc.syscall(434, pid, 0)
    else:
        raise RuntimeError('Linux pidfd_open unavailable on this architecture')
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--state', type=Path, default=Path('/root/data/discreteDomains-results'))
    parser.add_argument('--scope', choices=['query-peptide', 'ml-taskset', 'query-peptide-supplement'],
                        default='query-peptide')
    parser.add_argument('--prefix', default='')
    parser.add_argument('--reports-only', action='store_true')
    parser.add_argument('--wait-for-capture', type=int,
                        help='Wait for an already running capture via a Linux pidfd before continuing.')
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    lock = (args.state/'publisher.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(state, **fields):
        write_json(args.state/'publisher-status.json', dict(state=state, pid=os.getpid(),
                   updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), **fields))

    if args.wait_for_capture:
        try:
            fd = pidfd_open(args.wait_for_capture)
        except ProcessLookupError:
            pass
        else:
            command = Path(f'/proc/{args.wait_for_capture}/cmdline').read_bytes().split(b'\0')
            if b'prepare' not in command or not any(p.endswith(b'/migration/hf_results.py') for p in command):
                os.close(fd)
                raise RuntimeError('PID is not the expected result capture process')
            status('waiting_for_capture', capture_pid=args.wait_for_capture)
            try:
                select.select([fd], [], [])
            finally:
                os.close(fd)
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1')
    for action in ['prepare', 'upload']:
        status(action)
        command = [sys.executable, '-u', str(REPO/'migration/hf_results.py'),
            action, '--stage', str(args.state/'hf'), '--repo-id', args.repo_id,
            '--scope', args.scope, '--prefix', args.prefix]
        if args.reports_only:
            command.append('--reports-only')
        result = subprocess.run(command,
            cwd=REPO, env=env)
        if result.returncode:
            status('failed', action=action, returncode=result.returncode)
            raise SystemExit(result.returncode)
    status('complete', receipt=str(args.state/'hf-results-publication.json'))


if __name__ == '__main__':
    main()
