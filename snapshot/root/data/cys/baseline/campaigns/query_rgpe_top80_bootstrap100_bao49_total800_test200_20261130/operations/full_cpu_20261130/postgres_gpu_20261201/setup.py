"""Provision disk-backed isolated query databases on spare GPU-host CPUs."""
import json
import os
import pathlib
import sys
import time

OUT = pathlib.Path(__file__).resolve().parent
OP = OUT.parent
ROOT = OP.parents[1]
sys.path[:0] = [str(ROOT), str(OUT)]
import common
import copy_database


def main():
    assert common.socket.gethostname() == common.HOSTNAMES['LLMOptimizer3']
    own = common.lock(OUT / 'provision.lock')
    copy_database.OUT = OUT
    os.chmod('/root', 0o711)
    specs = common.load(OUT / 'specs.json')['workers']
    results = []
    for spec in specs:
        current = int(pathlib.Path('/sys/fs/cgroup/memory.current').read_text())
        limit = int(pathlib.Path('/sys/fs/cgroup/memory.max').read_text())
        if limit-current < 16*2**30:
            raise RuntimeError('Less than 16 GiB headroom; pause expansion')
        print(json.dumps(dict(slot=spec['slot'], stage='copy_and_validate', memory_GiB=current/2**30)), flush=True)
        results.append(copy_database.provision(spec))
        common.atomic(OUT / 'ready.json', dict(databases=results, at=time.time()))
    common.atomic(OUT / 'complete.json', dict(databases=results, at=time.time()))
    own.close()


if __name__ == '__main__':
    main()
