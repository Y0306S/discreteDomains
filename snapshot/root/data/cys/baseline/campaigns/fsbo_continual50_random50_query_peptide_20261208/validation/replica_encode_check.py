from pathlib import Path
import json,sys,time
import numpy as np
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'code'))
from common import read,atomic
from campaign_query_vae import QueryVAEBackend
pool=read(r/'query/initialization.json');task=next(iter(pool));plans=[x['plan'] for x in pool[task]['plans']]
client=QueryVAEBackend(r/'services/Controller.query_pool.json',task,plans[0]);encoded=[]
for offset in [0,1,2]:
 client.offset=offset;encoded.append(np.asarray(client.encode(plans)))
assert all(z.shape==(50,64) and np.isfinite(z).all() for z in encoded)
error=max(float(np.max(np.abs(z-encoded[0]))) for z in encoded[1:]);assert error<1e-5
atomic(r/'validation/replica_encode.json',dict(passed=True,task=task,replicas=3,plans=50,max_absolute_error=error,author_sha=read(r/'config.json')['domains']['query']['vae_sha256'],at=time.time()))
print(json.dumps(dict(passed=True,plans=50,replicas=3,max_absolute_error=error)))
