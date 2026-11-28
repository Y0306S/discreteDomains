"""Verified offline-source copies, preserving per-database SQL settings."""
import argparse
import concurrent.futures
import sys
from common import *
import provision_cpu5 as provision

def main():
    p=argparse.ArgumentParser();p.add_argument('host',choices=['LLMOptimizer4','LLMOptimizer5']);a=p.parse_args()
    require_host(a.host)
    policy=load(ROOT/f'scale_{a.host}.json')
    provision.OUT=ROOT/'scale_20261128'/a.host;provision.OUT.mkdir(parents=True,exist_ok=True)
    handle=(provision.OUT/'provision.lock').open('a');provision.fcntl.flock(handle,provision.fcntl.LOCK_EX|provision.fcntl.LOCK_NB)
    assert int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())>40*1024**3
    assert provision.shutil.disk_usage('/root/data').free>200*1024**3
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(provision.provision,policy['workers']))
    atomic(provision.OUT/'databases_ready.json',dict(databases=result,at=time.time()))
    print(json.dumps(dict(host=a.host,databases_ready=len(result))))

if __name__=='__main__':main()
