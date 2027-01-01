"""Idempotently launch the durable CPU-host worker manager over SSH."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'operations')]
from query_protocol import atomic
from start_services import live,QUERY_PY


def main(host):
    path=ROOT/'services'/f'{host}.manager.process.json'
    if path.exists() and live(json.loads(path.read_text())):
        print(path.read_text(),flush=True)
        return
    env=dict(os.environ,PYTHONPATH=str(ROOT/'query_deps'),CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    with (ROOT/'logs'/f'{host}.manager.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([QUERY_PY,str(ROOT/'code/run.py'),'host','--host',host],
            env=env,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True)
    stat=Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()
    receipt=dict(pid=child.pid,start_ticks=stat[19],host=host,at=time.time())
    atomic(path,receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True)
    main(parser.parse_args().host)
