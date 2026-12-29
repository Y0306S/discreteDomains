"""Controller admission with cgroup file-LRU and conservative slab accounting.

Linux inactive_file excludes shmem; subtracting shmem again hid reclaimable
cache. Credit clean inactive file pages and half of slab_reclaimable. Keep the
existing8GiB reserve and6GiB per-worker projected growth unchanged.
"""
from pathlib import Path
import dispatch

def available_from_stats(limit,current,stats):
    clean=max(0,int(stats.get('inactive_file',0))-int(stats.get('file_dirty',0))
              -int(stats.get('file_writeback',0)))
    slab=int(stats.get('slab_reclaimable',0))//2
    return min(limit,max(0,limit-current+clean+slab))

def memory_available():
    root=Path('/sys/fs/cgroup')
    limit=root.joinpath('memory.max').read_text().strip()
    if limit=='max':return dispatch.original_memory_available()
    stats=dict(line.split() for line in root.joinpath('memory.stat').read_text().splitlines())
    return available_from_stats(int(limit),int(root.joinpath('memory.current').read_text()),stats)

if __name__=='__main__':
    dispatch.original_memory_available=dispatch.memory_available
    dispatch.memory_available=memory_available
    dispatch.main()
