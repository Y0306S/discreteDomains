"""Seal validated implementation and start both authorized host pools."""
import json
import os
from pathlib import Path
import subprocess
import time
from campaign_io import sha
from qwen_inference_transport import http_json

ROOT=Path(__file__).resolve().parents[1]


def main():
    import fcntl
    lock=(ROOT/'services/finalize.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    required=['live_validation.json','bolt_live_validation.json','remote_validation.json','source_audit.json']
    for name in required:
        evidence=json.loads((ROOT/'evidence'/name).read_text())
        if evidence['status']!='passed':raise RuntimeError('Validation failed: '+name)
    for name,count in [('semantic_contract_final.log',15),('ml_parity_final.log',5)]:
        content=(ROOT/'evidence'/name).read_text()
        if f'Ran {count} tests' not in content or not content.rstrip().endswith('OK'):
            raise RuntimeError('Contract/parity checks did not pass: '+name)
    health=http_json('http://127.0.0.1:19020/health',timeout=10)
    if not health.get('ready') or health['adapter_verifications'][0]['verified_tensors']!=256:
        raise RuntimeError('SemanticOPT service is not verified and ready')
    # Exercise dynamic handoff registration idempotently without disturbing the live replica.
    registration=http_json('http://127.0.0.1:19020/add_replica',{'url':'http://127.0.0.1:19013'},timeout=10)
    if registration['replicas']!=1:raise RuntimeError('Unexpected initial replica count')
    settings=json.loads((ROOT/'settings.json').read_text())
    settings['status']='launched'
    settings['launch_time']=time.time()
    (ROOT/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    paths=[p for directory in ['code','assets'] for p in (ROOT/directory).rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
    paths.extend(ROOT/name for name in ['settings.json','protocol.json'])
    paths.extend(ROOT/'services'/name for name in ['pool.json','semantic3.json','semantic0.json','broker.json'])
    checksums={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
    (ROOT/'checksums.json').write_text(json.dumps(checksums,indent=2)+'\n')
    checks={
        'semantic_contract':dict(status='passed',evidence='evidence/semantic_contract_final.log'),
        'ml_behavioral_parity':dict(status='passed',evidence='evidence/ml_parity_final.log'),
        'frozen_split_and_sources':dict(status='passed',evidence='evidence/source_audit.json'),
        'real_bolt_10_starts_plus_lolbo':dict(status='passed',evidence='evidence/bolt_live_validation.json'),
        'real_semantic_and_late_context':dict(status='passed',evidence='evidence/live_validation.json'),
        'remote_cpu_and_tunnel':dict(status='passed',evidence='evidence/remote_validation.json'),
        'adapter_tensor_reload':dict(status='passed',evidence='evidence/semantic_health.json')}
    (ROOT/'launch_gates.json').write_text(json.dumps(dict(status='passed',checks=checks,at=time.time()),indent=2)+'\n')
    command=[settings['worker_python'],str(ROOT/'code/launch_host.py'),'--host','LLMOptimizer2']
    local=subprocess.run(command,capture_output=True,text=True,check=True)
    remote=subprocess.run(['ssh','-o','BatchMode=yes','LLMOptimizer4',
        settings['worker_python']+' '+str(ROOT/'code/launch_host.py')+' --host LLMOptimizer4'],capture_output=True,text=True,check=True)
    record=dict(at=time.time(),local=json.loads(local.stdout),remote=json.loads(remote.stdout),
                frozen_files=len(checksums),launch_gates='passed')
    (ROOT/'services/launch.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
