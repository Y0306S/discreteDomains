"""Finite host dispatcher with shared atomic task claims and isolated failures."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"code"))
from common import ROOT,PY,read,atomic,available,verify_pins,ticks

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);a=p.parse_args()
    cfg=verify_pins();spec=cfg['hosts'][a.host];assert socket.gethostname()==spec['hostname']
    # Four cores per peptide worker; retain original groups only for query ownership.
    groups=[g[i:i+4] for g in spec['groups'] for i in range(0,len(g),4)]
    stopping=[False];live={}
    def stop(*args):stopping[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while True:
        state=read(ROOT/'peptide_state.json');halt=stopping[0] or (ROOT/'STOP').exists()
        for slot,d in list(live.items()):
            proc=d['process'];code=proc.poll()
            if code is None:
                if halt and not d.get('stop_sent'):proc.send_signal(signal.SIGTERM);d['stop_sent']=True
                continue
            directory=Path(d['recipe']).parent/'runs'/d['task']
            if not (directory/'complete.json').exists() and not halt:
                atomic(directory/'failed.json',dict(task=d['task'],host=a.host,exit_code=code,at=time.time(),manual_review_required=True))
            # The claim is campaign-owned and empty except for its identity file.
            claim=Path(d['claim']);(claim/'owner.json').unlink();claim.rmdir();del live[slot]
        reason='waiting_for_stage'
        if state.get('status')=='complete' and not live:break
        if halt and not live:break
        if not halt and not (ROOT/'PAUSE').exists() and state.get('status')=='evaluating':
            recipepath=Path(state['recipe']);recipe=read(recipepath);domain=recipe['domain'];assert domain=='peptide'
            # Restore normal worker groups at each admission; exclusive final-task
            # promotion must not leave the next cohort with one 64-core worker.
            groups=[g[i:i+4] for g in spec['groups'] for i in range(0,len(g),4)]
            # Once query is complete and only one peptide task remains in the
            # cohort, give it the full Host4 CPU quota. This avoids spending
            # hours fitting the final large surrogate on a four-core slice.
            if a.host=='LLMOptimizer4' and not live:
                unfinished=[task for task in recipe['tasks']
                    if not (recipepath.parent/'runs'/task/'complete.json').exists()
                    and not (recipepath.parent/'runs'/task/'failed.json').exists()]
                if len(unfinished)==1 and not (ROOT/'query/group4/validated.json').exists():
                    raise RuntimeError('Query is not validated; refusing exclusive CPU promotion')
                if len(unfinished)==1 and (ROOT/'query/group4/validated.json').exists():
                    groups=[list(range(64))]
            for slot,group in enumerate(groups):
                # Original queues retain the in-flight query. Never share its cores.
                original=read(ROOT/'dispatch'/(a.host+'.json'))
                reserved={tuple(x['cpu_group']) for x in original.get('live',[])}
                reserved_cpus={cpu for g in reserved for cpu in g}
                if slot in live or set(group)&reserved_cpus:continue
                # Current RSS is already charged. Reserve 2 GiB additional growth per
                # admitted peptide worker plus fixed host headroom; recheck each admission.
                if available()<(spec['reserve_gib']+2*(len(live)+len(reserved)+1))*2**30:reason='memory_headroom';break
                if domain=='query':
                    pg=ROOT/'infrastructure'/('%s.w%02d.json'%(a.host,slot))
                    if not pg.exists():reason='waiting_for_database';continue
                selected=None
                for task in recipe['tasks']:
                    directory=recipepath.parent/'runs'/task
                    if (directory/'complete.json').exists() or (directory/'failed.json').exists():continue
                    claim=recipepath.parent/'claims'/task
                    claim.parent.mkdir(parents=True,exist_ok=True)
                    try:claim.mkdir()
                    except FileExistsError:continue
                    selected=task;break
                if selected is None:reason='all_tasks_claimed_or_completed';break
                command=[PY,'-u',str(ROOT/'code/worker.py'),'--recipe',str(recipepath),'--task',selected,'--cpus',','.join(map(str,group)),
                    '--vae-pool',str(ROOT/'services'/(a.host+'.query_pool.json')),'--peptide-port',str((22860 if a.host in ['Controller','LLMOptimizer3'] else 23860)+slot%4)]
                if domain=='query':command+=['--db-port',str(read(pg)['port'])]
                directory.mkdir(parents=True,exist_ok=True)
                with (directory/'worker.log').open('ab') as f:
                    proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                record=dict(task=selected,host=a.host,pid=proc.pid,start_ticks=ticks(proc.pid),cpu_group=group,recipe=str(recipepath),claim=str(claim),at=time.time(),command=command)
                atomic(claim/'owner.json',record);atomic(directory/'process.json',record)
                live[slot]=dict(record,process=proc);reason='running'
        atomic(ROOT/'dispatch'/('peptide_'+a.host+'.json'),dict(at=time.time(),host=a.host,status='stopping' if halt else 'running',admission=reason,
            available_memory_gib=available()/2**30,live=[{k:v for k,v in d.items() if k!='process'} for d in live.values()]))
        time.sleep(5)
    atomic(ROOT/'dispatch'/('peptide_'+a.host+'.json'),dict(at=time.time(),host=a.host,status='finished',live=[]))

if __name__=='__main__':main()
