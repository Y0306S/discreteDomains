#!/usr/bin/env python3
"""Launch isolated round-1 full SFT jobs on GPU groups 0-3 and 4-7."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import yaml

ROOT = Path(__file__).resolve().parent
PY = '/root/data/cys/envs/openbox_qwen_eval/bin/python'
TRAIN = '/root/data/cys/LLMOptimizer/LlamaFactory/src/train.py'
BASE = '/root/eb-public/huggingface-models/Qwen/Qwen3.5-9B'


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def ticks(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return fields[19]


def main():
    records=[]
    for domain, gpus in [('peptide','0,1,2,3'),('query','4,5,6,7')]:
        cfg=ROOT/'round1'/'training'/f'{domain}.yaml'
        log=ROOT/'round1'/'training'/f'{domain}.log'
        env=dict(os.environ, PATH=str(Path(PY).parent)+os.pathsep+os.environ.get('PATH',''),
                 CUDA_VISIBLE_DEVICES=gpus, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8',
                 TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled', HF_HUB_OFFLINE='1',
                 TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
        stream=log.open('ab',buffering=0)
        command=[PY,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4',TRAIN,str(cfg)]
        process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,
             stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        record=dict(domain=domain,gpus=gpus,pid=process.pid,start_ticks=ticks(process.pid),
          command=command,config=str(cfg),config_sha256=digest(cfg),log=str(log),started_at=time.time())
        records.append(record)
        print(json.dumps(record),flush=True)
        stream.close()
    (ROOT/'round1'/'training'/'launch_receipt.json').write_text(json.dumps(
        dict(status='launched',jobs=records,at=time.time()),indent=2)+'\n')


if __name__=='__main__': main()
