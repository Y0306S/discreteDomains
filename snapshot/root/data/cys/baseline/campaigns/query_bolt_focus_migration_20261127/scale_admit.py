"""Admit only checked, isolated databases and exact-model VAE endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from common import *
from scale_workers import validate, fleet

def main():
    p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('count',type=int);a=p.parse_args()
    require_host(a.host);path=ROOT/f'scale_{a.host}.json';policy=load(path);validate(policy)
    assert policy['admitted_workers']<a.count<=len(policy['workers'])
    assert alive(load(ROOT/'processes'/f'scale_{a.host}_supervisor.json'))
    assert alive(load(ROOT/'processes'/f'scale_{a.host}_forward.json'))
    free=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
    assert free>32*1024**3,'Insufficient measured memory headroom'
    def health(endpoint):
        with urllib.request.urlopen(endpoint+'/health',timeout=120) as r:d=json.load(r)
        assert d['checkpoint_sha256']=='eebbe1ee70209aec6b8236d3c01d43c0d3591e52f9bbc23e311c610712e0204d'
        return d
    with ThreadPoolExecutor(max_workers=8) as pool:services=list(pool.map(health,policy['vae_endpoints']))
    checks=[]
    for spec in policy['workers'][policy['admitted_workers']:a.count]:
        assert load(ROOT/'scale_20261128'/a.host/f'slot{spec["slot"]}'/'ready.json')['ready']
        assert not (ROOT/'processes'/f'sql{spec["slot"]:02}.json').exists()
        checks.append(dict(slot=spec['slot'],**fleet.database_check(spec)))
    old=policy['admitted_workers'];policy['admitted_workers']=a.count;atomic(path,policy)
    result=dict(host=a.host,previous=old,admitted=a.count,memory_headroom_gib=free/2**30,healthy_vae=len(services),database_checks=checks,at=time.time())
    atomic(ROOT/'scale_20261128'/a.host/f'admitted_{a.count:02}.json',result)
    print(json.dumps(result))

if __name__=='__main__':main()
