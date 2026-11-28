"""Bounded resource and VAE queue sample; no optimization or SQL calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import statistics
import urllib.request
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('--seconds',type=int,default=30);p.add_argument('--label',default='sample');a=p.parse_args();require_host(a.host)
    def cpu():return {k:int(v) for k,v in (l.split() for l in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())}
    def health(i):
        with urllib.request.urlopen(f'http://127.0.0.1:{23300+i}/health',timeout=120) as r:return json.load(r)
    def allhealth():
        with ThreadPoolExecutor(max_workers=24) as pool:return list(pool.map(health,range(24)))
    gpu=a.host=='LLMOptimizer3';before_services=allhealth() if gpu else []
    before=cpu();start=time.monotonic();samples=[]
    for _ in range(a.seconds//2):
        if gpu:
            output=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=10)
            samples.append([[float(x.strip()) for x in l.split(',')] for l in output.splitlines()])
        time.sleep(2)
    after=cpu();elapsed=time.monotonic()-start
    mem={k:int(v) for k,v in (l.split() for l in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())}
    result=dict(host=a.host,seconds=elapsed,cpu_equivalents=(after['usage_usec']-before['usage_usec'])/1e6/elapsed,
        throttled_periods=after.get('nr_throttled',0)-before.get('nr_throttled',0),periods=after.get('nr_periods',0)-before.get('nr_periods',0),
        memory_gib=int(Path('/sys/fs/cgroup/memory.current').read_text())/2**30,
        inactive_file_gib=mem.get('inactive_file',0)/2**30,memory_events=Path('/sys/fs/cgroup/memory.events').read_text(),at=time.time())
    if gpu:
        after_services=allhealth();rows=[]
        for i,(b,z) in enumerate(zip(before_services,after_services)):
            calls=z['requests']-b['requests'];queue=sum(v['queue_seconds'] for v in z['operations'].values())-sum(v['queue_seconds'] for v in b['operations'].values())
            execution=sum(v['execution_seconds'] for v in z['operations'].values())-sum(v['execution_seconds'] for v in b['operations'].values())
            rows.append(dict(slot=i,gpu=z['gpu'],requests=calls,errors=z['errors']-b['errors'],queue_seconds=queue,execution_seconds=execution,mean_queue_seconds=queue/calls if calls else 0))
        result.update(services=rows,mean_gpu_percent=statistics.mean(v[1] for s in samples for v in s),
            gpus=[dict(gpu=i,mean_percent=statistics.mean(next(v[1] for v in s if v[0]==i) for s in samples),memory_mib=next(v[2] for v in samples[-1] if v[0]==i)) for i in range(16)])
    atomic(ROOT/'scale_20261128'/f'{a.label}_{a.host}.json',result);print(json.dumps(result))

if __name__=='__main__':main()
