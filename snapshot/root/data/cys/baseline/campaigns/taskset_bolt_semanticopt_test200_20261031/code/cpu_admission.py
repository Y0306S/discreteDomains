"""Host-local, quota-aware admission shared by both independent methods."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import time


@contextlib.contextmanager
def evaluation_slot(root, host, settings, method):
    pool = settings['cpu_pools'][host]
    directory = Path(root) / 'services' / ('admission_' + host)
    directory.mkdir(parents=True, exist_ok=True)
    claimed = None
    while claimed is None:
        lock = (directory / 'controller.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            path = directory / 'state.json'
            state = json.loads(path.read_text()) if path.exists() else dict(limit=pool['initial_workers'], tokens={})
            now = time.time()
            for pid in list(state['tokens']):
                try:
                    os.kill(int(pid), 0)
                except ProcessLookupError:
                    del state['tokens'][pid]
            usage = int(dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
            if now - state.get('sample_at', 0) >= 15:
                elapsed = now - state.get('sample_at', now)
                used = (usage - state.get('sample_usage', usage)) / max(elapsed, 1) / 1e6
                target = pool['quota'] - pool['reserve_cores']
                memory = int(Path('/sys/fs/cgroup/memory.current').read_text())
                ceiling = Path('/sys/fs/cgroup/memory.max').read_text().strip()
                memory_pressure = ceiling != 'max' and memory > int(ceiling) * .85
                # Change only the next admissions. A running evaluation is never killed.
                if memory_pressure or used > target + .5:
                    state['limit'] = max(2, state['limit'] - max(1, int(used-target)))
                elif used < target - 1:
                    state['limit'] = min(pool['max_new_workers'], state['limit'] + max(1, min(3, int(target-used))))
                state.update(sample_at=now, sample_usage=usage, used_cores=used,
                             memory_bytes=memory, memory_pressure=memory_pressure)
            if len(state['tokens']) < state['limit']:
                state['tokens'][str(os.getpid())] = dict(method=method, admitted=now)
                claimed = True
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(state, sort_keys=True))
            temp.replace(path)
        finally:
            lock.close()
        if claimed is None:
            time.sleep(3)
    try:
        yield
    finally:
        with (directory / 'controller.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads((directory / 'state.json').read_text())
            state['tokens'].pop(str(os.getpid()), None)
            temp = directory / 'state.tmp'
            temp.write_text(json.dumps(state, sort_keys=True))
            temp.replace(directory / 'state.json')
