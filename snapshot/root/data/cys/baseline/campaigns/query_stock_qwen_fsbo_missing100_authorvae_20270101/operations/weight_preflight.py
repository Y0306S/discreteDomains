"""Hash actual official stock-model weights once, before starting timed runs."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from query_protocol import atomic

if __name__=='__main__':
    recipe=json.loads((ROOT/'recipe.json').read_text())
    base=Path(recipe['models']['orpo']['checkpoint'])
    shards={}
    for p in sorted(base.glob('*.safetensors')):
        with p.open('rb') as stream:shards[p.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    expected=json.loads((ROOT/'assets/base_weight_identity.json').read_text())['shards']
    if shards!=expected:raise ValueError('Stock Qwen weight content differs from captured model')
    atomic(ROOT/'evidence/base_weight_files.json',dict(base=str(base),shards=shards,verified_at=time.time()))
    print('Verified',len(shards),'official stock-model weight files.')
