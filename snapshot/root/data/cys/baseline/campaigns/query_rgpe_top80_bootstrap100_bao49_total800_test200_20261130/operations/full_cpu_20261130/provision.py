"""Create four additional validated PostgreSQL copies on otherwise unused CPUs."""
import argparse,concurrent.futures,sys
from pathlib import Path
OPSROOT=Path(__file__).resolve().parent
ROOT=OPSROOT.parents[1]
sys.path.insert(0,str(ROOT))
import common as current
sys.path.insert(0,str(current.MIG))
# The existing copy utility imports its own original campaign common module.
sys.modules.pop('common',None)
import provision_cpu5 as provision

def main():
 p=argparse.ArgumentParser();p.add_argument('host');a=p.parse_args()
 if current.socket.gethostname()!=current.HOSTNAMES[a.host]:raise RuntimeError('Wrong provision host')
 cfg=current.load(OPSROOT/'allocation.json');specs=[s for s in cfg['workers'] if s['host']==a.host and s.get('new_database')]
 provision.OUT=OPSROOT/a.host;provision.OUT.mkdir(parents=True,exist_ok=True)
 own=current.lock(provision.OUT/'provision.lock')
 headroom=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
 if headroom<60*1024**3:raise RuntimeError('Less than 60 GiB memory headroom before RAM database expansion')
 if provision.shutil.disk_usage('/root/data').free<100*1024**3:raise RuntimeError('Insufficient scratch storage')
 with concurrent.futures.ThreadPoolExecutor(2) as ex:results=list(ex.map(provision.provision,specs))
 current.atomic(provision.OUT/'ready.json',dict(databases=results,at=current.time.time()))

if __name__=='__main__':main()
