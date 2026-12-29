"""Private disposable RAM PostgreSQL workers; retain canonical offline disk source."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from common import ROOT,read,atomic,sha

SOURCE=Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/databases/LLMOptimizer4/w22')
BIN=Path('/root/data/cys/envs/pg16/bin')

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',required=True);a=p.parse_args()
    cfg=read(ROOT/'config.json');spec=cfg['hosts'][a.host];assert socket.gethostname()==spec['hostname']
    result=subprocess.check_output([str(BIN/'pg_controldata'),str(SOURCE)],text=True,env=dict(os.environ,LC_ALL='C'))
    assert 'shut down' in next(x for x in result.splitlines() if 'Database cluster state' in x)
    parent=Path('/dev/shm/fsbo_continual50_20261208')/a.host
    parent.mkdir(parents=True,exist_ok=True)
    def one(index):
        group=spec['groups'][index];d=parent/('w%02d'%index);port=24800+index
        receipt=ROOT/'infrastructure'/('%s.w%02d.json'%(a.host,index))
        if receipt.exists():
            old=read(receipt)
            if (d/'postmaster.pid').exists():
                with socket.socket() as sock:
                    if sock.connect_ex(('127.0.0.1',port))==0:return old
        if d.exists():raise RuntimeError('Partial RAM clone needs audit: '+str(d))
        if shutil.disk_usage(parent).free<10*2**30:raise RuntimeError('Insufficient tmpfs capacity')
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Unowned PostgreSQL port occupied')
        print(json.dumps(dict(host=a.host,slot=index,action='copying_RAM_database')),flush=True)
        shutil.copytree(SOURCE,d,symlinks=True,ignore=shutil.ignore_patterns('postmaster.pid','postmaster.opts','*.log'))
        for link in (d/'pg_tblspc').iterdir():
            assert link.is_symlink();original=link.resolve();target=parent/('w%02d_tablespace_%s'%(index,link.name))
            shutil.copytree(original,target,symlinks=True);link.unlink();link.symlink_to(target)
        paths=[d]+list(parent.glob('w%02d_tablespace_*'%index))
        for path in paths:
            for current,dirs,files in os.walk(path):
                os.chown(current,10000,10000)
                for name in dirs+files:
                    p=Path(current)/name
                    if not p.is_symlink():os.chown(p,10000,10000)
            path.chmod(0o700)
        sockdir=parent/('socket%02d'%index);sockdir.mkdir(mode=0o700);os.chown(sockdir,10000,10000)
        opts=['-p',str(port),'-h','127.0.0.1','-k',str(sockdir),
            '-c','dynamic_library_path=/root/data/cys/envs/hpo_benchmark/lib:/root/data/cys/envs/pg16/lib',
            '-c','shared_buffers=1GB','-c','work_mem=64MB','-c','max_connections=20',
            '-c','max_parallel_workers_per_gather=2','-c','max_parallel_workers=2',
            '-c','max_worker_processes=4','-c','temp_file_limit=2GB','-c','default_transaction_read_only=on']
        import shlex
        command=['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-c',','.join(map(str,group)),str(BIN/'pg_ctl'),'-D',str(d),'-l',str(d/'campaign.log'),'-o',shlex.join(opts),'-w','-t','120','start']
        subprocess.run(command,check=True,timeout=150,capture_output=True,text=True)
        import psycopg
        with psycopg.connect(host='127.0.0.1',port=port,dbname='imdb',user='imdb',password='imdb',autocommit=True) as conn:
            conn.execute("LOAD 'pg_hint_plan'")
            assert conn.execute('SELECT count(*) FROM title').fetchone()[0]==2528312
            tablespaces=conn.execute('SELECT oid,pg_tablespace_location(oid) FROM pg_tablespace WHERE oid>16384').fetchall()
        for oid,path in tablespaces:assert str(parent) in path
        record=dict(host=a.host,slot=index,cpus=group,port=port,pgdata=str(d),source=str(SOURCE),disposable_RAM_copy=True,
            source_control_sha256=sha(SOURCE/'global/pg_control'),tablespaces=tablespaces,validated=True,at=time.time())
        atomic(receipt,record);print(json.dumps(record),flush=True);return record
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:records=list(ex.map(one,range(len(spec['groups']))))
    atomic(ROOT/'infrastructure'/(a.host+'.databases.json'),records)

if __name__=='__main__':main()
