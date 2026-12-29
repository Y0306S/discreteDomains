"""Prepare extra isolated databases without launching any BOLT evaluation."""
import argparse
import shutil
import socket
import sys
from pathlib import Path

OP = Path(__file__).resolve().parent
sys.path.insert(0, str(OP.parents[1]))
from common import *
import copy_database


def main(host):
    cfg = load(OP/'allocation.json')
    assert socket.gethostname() == cfg['hosts'][host]
    for name, expected in load(OP/'pins.json').items():
        assert sha(OP/name) == expected, name
    folder = OP/host
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder/'provision.lock'):
        atomic(folder/'provision_process.json', dict(pid=os.getpid(), start_ticks=ticks(os.getpid()), host=host))
        selected = [s for s in cfg['workers'] if s['host']==host and s['slot']>=52]
        ready = []
        for spec in selected:
            if (OP/'STOP_provision').exists():
                break
            atomic(folder/'provision_status.json', dict(status='provisioning', current_slot=spec['slot'], ready=len(ready), total=len(selected)))
            if spec.get('reused_stopped_trial_database'):
                # Validation is read-only: the old experiment is deliberately stopped.
                from campaign_queue import database
                result = database(spec, full=True)
            else:
                assert shutil.disk_usage('/root/data').free > 100*2**30
                mem = resources()
                assert memory_headroom(mem) > 24, 'Insufficient memory headroom including clean inactive disk cache'
                result = copy_database.provision(spec)
            atomic(folder/f"database_{spec['slot']}.json", result)
            ready.append(spec['slot'])
            atomic(folder/'provision_status.json', dict(status='provisioning', ready=len(ready), ready_slots=ready, total=len(selected)))
        atomic(folder/'provision_status.json', dict(status='ready' if len(ready)==len(selected) else 'stopped', ready=len(ready), ready_slots=ready, total=len(selected)))
        print(json.dumps(dict(host=host, ready=len(ready), total=len(selected))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('host', choices=['LLMOptimizer4', 'LLMOptimizer5'])
    main(parser.parse_args().host)
