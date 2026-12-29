"""Hold database locks on the PostgreSQL host for the lifetime of an SSH stream."""
import argparse
import sys
from common import *


def main():
    parser=argparse.ArgumentParser();parser.add_argument('slot',type=int);args=parser.parse_args()
    spec=next(s for s in load(ROOT/'placement.json') if s['slot']==args.slot)
    if socket.gethostname()!=HOSTNAMES[spec['host']]:raise ValueError('Wrong database lease host')
    own=lock(ROOT/'services'/('remote_slot%s.lock'%args.slot))
    original=lock(BOLT/'services'/('slot%s.lock'%args.slot))
    sys.path.insert(0,str(OPS));import fleet
    checked=fleet.database_check(spec)
    atomic(ROOT/'services'/('remote_slot%s.json'%args.slot),dict(pid=os.getpid(),
        start_ticks=ticks(os.getpid()),host=socket.gethostname(),status='leased',check=checked,at=time.time()))
    print('READY',flush=True)
    try:
        for line in sys.stdin:
            if line.strip()=='close':break
    finally:
        atomic(ROOT/'services'/('remote_slot%s.json'%args.slot),dict(status='released',at=time.time()))
        original.close();own.close()


if __name__=='__main__':main()
