"""Inspect idle leased SQL lanes and measure a training-only oracle canary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'query_deps')]
from run import read, lock, inspect_lane, configure
from query_protocol import atomic, canonical


def main(host):
    lanes=read('allocation.json')['hosts'][host]['slots']
    checked=[]
    for lane in lanes:
        with lock(Path(lane['pgdata'])/'.bolt_cpu_use.lock'):
            configure(lane)
            resource=inspect_lane(lane)
            # Exclude check time from the immutable measurement identity.
            resource['profile_sha256']=hashlib.sha256(canonical(
                {k:v for k,v in resource.items() if k!='at'}).encode()).hexdigest()
            atomic(ROOT/'evidence'/f"{host}.slot{lane['slot']:02}.json",resource)
            checked.append(lane['slot'])
    lane=lanes[0]
    with lock(Path(lane['pgdata'])/'.bolt_cpu_use.lock'):
        configure(lane)
        from query_data import definition, canonicalize
        from random_plans import query_proposal
        from backends import oracle
        task='CEB_10A19'
        d,c,_,_=definition(task)
        rng=random.Random(867)
        plan=canonicalize(task,query_proposal(d,c,rng)['plan'],strict=True)
        measurement=oracle(task,10)(plan)
        assert measurement['status'] in ['completed','timeout']
        atomic(ROOT/'evidence'/f'{host}.oracle_canary.json',dict(
            passed=True,task=task,split='train800',plan=plan,result=measurement,
            checked_lanes=checked,heldout_oracle_calls=0,at=time.time()))
    print(json.dumps(dict(host=host,checked_lanes=checked,oracle_canary=measurement)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',required=True)
    main(parser.parse_args().host)
