"""Host-local supervision for eight added VAEs, global dispatcher and tunnels."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
OP = OUT.parent
ROOT = OP.parents[1]
sys.path.insert(0, str(ROOT))
from common import *


def main(host):
    if socket.gethostname() != HOSTNAMES[host]:
        raise RuntimeError('Service supervisor must run on its designated host')
    own = lock(OUT / (host + '.lock'))
    atomic(OUT / (host + '_supervisor.json'), dict(pid=os.getpid(), start_ticks=ticks(os.getpid()), at=time.time()))
    jobs = load(OUT / 'services.json')[host]
    while not (OUT / 'STOP').exists():
        states = []
        for job in jobs:
            path = OUT / (host + '_' + job['name'] + '.json')
            record = load(path)
            if not alive(record):
                with (OUT / (host + '_' + job['name'] + '.log')).open('ab', buffering=0) as stream:
                    child = subprocess.Popen(job['command'], env=environment(), stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                record = dict(pid=child.pid, start_ticks=ticks(child.pid), name=job['name'], at=time.time())
                atomic(path, record)
            states.append(dict(name=job['name'], live=alive(record), pid=record['pid']))
        atomic(OUT / (host + '_status.json'), dict(host=host, services=states, at=time.time()))
        time.sleep(10)
    own.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('host', choices=list(HOSTNAMES))
    main(parser.parse_args().host)
