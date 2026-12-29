"""Existing exact FP64 math with a bounded source cache for A16 GPUs."""
import sys
sys.path.insert(0,'/root/data/cys/rgpe_exact_acceleration_20261104/code')
import cuda_service
from fast_math import Math


class CampaignMath(Math):
    def __init__(self):
        super().__init__()
        self.cache_limit_bytes=2*2**30


cuda_service.Math=CampaignMath
if __name__=='__main__':cuda_service.main()
