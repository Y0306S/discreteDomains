"""Create independently verified controller DBs, with no benchmark evaluations."""
import json
import shutil
import socket
import sys
from pathlib import Path
OP=Path(__file__).resolve().parent
sys.path.insert(0,str(OP.parents[1]))
from common import *
import copy_database


def main():
    assert socket.gethostname()=='cs-94bac-0693e-server'
    with lock(OP/'Controller/provision.lock'):
        atomic(OP/'Controller/provision_process.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid())))
        specs=load(OP/'controller_workers.json')
        ready=[]
        for spec in specs:
            if (OP/'STOP_provision').exists():
                break
            while memory_headroom(resources())<14:
                atomic(OP/'Controller/provision_status.json',dict(status='waiting_for_memory',ready=len(ready),total=16))
                time.sleep(15)
            assert shutil.disk_usage('/root/data').free>100*2**30
            atomic(OP/'Controller/provision_status.json',dict(status='provisioning',slot=spec['slot'],ready=len(ready),total=16))
            result=copy_database.provision(spec)
            atomic(spec['ready_receipt'],result)
            ready.append(spec['slot'])
        atomic(OP/'Controller/provision_status.json',dict(status='ready' if len(ready)==16 else 'stopped',ready=len(ready),total=16,ready_slots=ready))


if __name__=='__main__':
    main()
