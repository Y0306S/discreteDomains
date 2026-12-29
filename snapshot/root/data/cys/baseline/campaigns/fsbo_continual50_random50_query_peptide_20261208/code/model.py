"""Unchanged native FSBO target fit and correlated posterior, with bounded CPU threads."""
import argparse
import os
import sys
from common import ROOT, read, sha, configure, bind_threads

def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',required=True);p.add_argument('--cpus',required=True);a=p.parse_args()
    cpus=list(map(int,a.cpus.split(',')));limits=configure(cpus);r=read(a.recipe)
    if sha(r['fsbo_weights'])!=r['fsbo_weights_sha256']:raise ValueError('FSBO weights changed')
    from peptide_transfer_models import receive,send,FSBOBackend
    from query_fsbo_model import QueryFSBOModel
    wire=sys.stdout.buffer;sys.stdout=sys.stderr
    backend=(QueryFSBOModel if r['domain']=='query' else FSBOBackend)(r)
    import torch
    torch.set_num_threads(len(cpus));bind_threads(cpus)
    while True:
        request=receive(sys.stdin.buffer)
        if request is None or request['op']=='close':break
        try:
            op=request.pop('op');assert op in ('fit','sample')
            result=getattr(backend,op)(**request);send(wire,dict(result=result))
        except Exception:
            import traceback
            send(wire,dict(error=traceback.format_exc()))

if __name__=='__main__':main()
