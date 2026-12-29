import os,json,socket,time
from pathlib import Path
c=Path('/sys/fs/cgroup')
def usage():return dict(x.split() for x in (c/'cpu.stat').read_text().splitlines())
a=usage();start=time.monotonic();time.sleep(5);b=usage()
processes=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if not args:continue
  stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  if any(x in args for x in ['task.py run-task','vae_server.py','query_vae','math_service.py','supervisor.py']):processes.append(dict(pid=int(p.name),cpu_seconds=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK'),rss_mib=int((p/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20,affinity=sorted(os.sched_getaffinity(int(p.name))),args=args[:450]))
 except (OSError,ValueError,ProcessLookupError):pass
print(json.dumps(dict(host=socket.gethostname(),affinity=sorted(os.sched_getaffinity(0)),cpu_max=(c/'cpu.max').read_text().strip(),cpu_cores_used=(int(b['usage_usec'])-int(a['usage_usec']))/1e6/(time.monotonic()-start),cpu_pressure=(c/'cpu.pressure').read_text(),memory_max=(c/'memory.max').read_text().strip(),memory_current=(c/'memory.current').read_text().strip(),memory_stat=dict(x.split() for x in (c/'memory.stat').read_text().splitlines()),processes=processes)))
