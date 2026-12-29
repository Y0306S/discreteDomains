"""Operational CPU grouping around the unchanged scientific task runner."""
import argparse
import os
from pathlib import Path
import sys

def configure(cpus):
    if not cpus or len(cpus)!=len(set(cpus)):raise ValueError('Invalid CPU group')
    if not set(cpus)<=set(os.sched_getaffinity(0)):raise ValueError('Unavailable CPU')
    os.sched_setaffinity(0,set(cpus))
    threads=len(cpus)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_MAIN_FREE='1',OMP_PROC_BIND='close',GOMP_CPU_AFFINITY=' '.join(map(str,cpus)))
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=threads)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--task',required=True)
    p.add_argument('--cpus',required=True)
    p.add_argument('--server',required=True)
    p.add_argument('--stop-after-events',type=int)
    p.add_argument('--launch',action='store_true')
    a=p.parse_args();cpus=[int(c) for c in a.cpus.split(',')]
    limits=configure(cpus)
    import task as runner
    for tid in Path('/proc/self/task').iterdir():
        try:os.sched_setaffinity(int(tid.name),set(cpus))
        except ProcessLookupError:pass
    a.cpu=cpus[0]
    runner.run_task(a)

if __name__=='__main__':main()
