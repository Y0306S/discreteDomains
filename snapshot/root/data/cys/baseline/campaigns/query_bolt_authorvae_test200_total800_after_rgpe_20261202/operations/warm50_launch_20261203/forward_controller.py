"""Own and restore the controller's author-VAE SSH forwards for this finite campaign."""
import sys
from pathlib import Path
N=Path(__file__).resolve().parent
R=N.parents[1]
sys.path.insert(0,str(R))
from common import *
with lock(N/'Controller/vae_forward.lock'):
    atomic(N/'Controller/vae_forward_process.json',dict(pid=os.getpid(),start_ticks=ticks(os.getpid())))
    while not (N/'STOP_forward').exists() and not all((R/'runs'/t/'complete.json').exists() for t in recipe()['tasks']):
        cmd=['ssh','-N','-T','-o','BatchMode=yes','-o','ControlMaster=no','-o','ControlPath=none',
             '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3']
        for i in range(48):cmd+=['-L',f'127.0.0.1:{24300+i}:127.0.0.1:{23300+i}']
        cmd+=['LLMOptimizer3']
        with (N/'Controller/vae_forward.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        atomic(N/'Controller/vae_forward_child.json',dict(pid=child.pid,start_ticks=ticks(child.pid)))
        try:
            while child.poll() is None:
                if (N/'STOP_forward').exists() or all((R/'runs'/t/'complete.json').exists() for t in recipe()['tasks']):
                    child.terminate();break
                time.sleep(15)
            child.wait(timeout=30)
        finally:
            if child.poll() is None:child.kill();child.wait()
        time.sleep(15)
