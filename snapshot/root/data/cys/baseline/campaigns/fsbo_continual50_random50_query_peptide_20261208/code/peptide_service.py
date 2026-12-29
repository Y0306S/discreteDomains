"""Author peptide VAE held frozen; posterior means, native decode and APEX only."""
import argparse
import hashlib
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import json
import os
import pickle
import random
import sys
import threading
import time
from common import ROOT,read,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--cpu',type=int,required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args()
    os.sched_setaffinity(0,{a.cpu});os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import torch
    torch.set_num_threads(1)
    cfg=read(ROOT/'config.json')['domains']['peptide'];assert sha(cfg['vae'])==cfg['vae_sha256']
    upstream='/root/data/cys/BOLT/optimization/peptides';sys.path.insert(0,upstream);os.chdir(upstream)
    from lolbo.info_transformer_vae_objective import ApexConstrainedDiverseObjective
    objective=ApexConstrainedDiverseObjective(task_id='apex',task_specific_args=['bacteria_0'],path_to_vae_statedict=cfg['vae'],max_string_length=30)
    objective.vae.eval().requires_grad_(False)
    mutex=threading.Lock();stats=dict(started=time.time(),requests=0,errors=0,oracle_calls=0,gpu=a.gpu,vae_sha256=cfg['vae_sha256'],vae_frozen=True)
    token=(ROOT/'services/token').read_text().strip()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,payload,kind='application/octet-stream'):
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def do_GET(self):self.reply(json.dumps(stats).encode(),'application/json')
        def do_POST(self):
            if self.headers.get('Authorization')!='Bearer '+token:self.send_error(403);return
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<16*2**20:self.send_error(413);return
            request=pickle.loads(self.rfile.read(n))
            with mutex:
                try:
                    with torch.random.fork_rng(devices=[0]),torch.no_grad():
                        old=random.getstate();random.seed(request['seed']);torch.manual_seed(request['seed'])
                        try:
                            op=request['op'];stats['requests']+=1
                            if op=='encode':
                                seq=request['sequences'];tokens=objective.dataobj.tokenize_sequence(seq)
                                encoded=[objective.dataobj.encode(s).unsqueeze(0) for s in tokens]
                                mean,_=objective.vae.encode(objective.dataobj.collate_fn(encoded).cuda())
                                result=mean.reshape(len(seq),256).cpu().numpy()
                            elif op=='decode':result=objective.vae_decode(torch.as_tensor(request['z']))
                            elif op=='oracle':
                                seq=request['sequences'];result=list(objective.query_oracle(seq));stats['oracle_calls']+=len(seq)
                            else:raise ValueError('Unknown operation')
                        finally:random.setstate(old)
                    payload=pickle.dumps(dict(result=result),protocol=4)
                except Exception:
                    import traceback
                    stats['errors']+=1;payload=pickle.dumps(dict(error=traceback.format_exc()),protocol=4)
            self.reply(payload)
    print(json.dumps(dict(status='ready',port=a.port,**stats)),flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
