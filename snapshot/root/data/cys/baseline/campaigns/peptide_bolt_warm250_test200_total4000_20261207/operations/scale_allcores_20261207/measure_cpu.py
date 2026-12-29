from pathlib import Path
import json,socket,time,sys
ROOT=Path(__file__).resolve().parents[2]
C=Path('/sys/fs/cgroup')
def usage():return int(dict(x.split() for x in (C/'cpu.stat').read_text().splitlines())['usage_usec'])
start=time.monotonic();before=usage();time.sleep(5);seconds=time.monotonic()-start;cores=(usage()-before)/1e6/seconds
result=dict(at=time.time(),host=sys.argv[1],hostname=socket.gethostname(),cpu_max=(C/'cpu.max').read_text().strip(),measured_cpu_cores=cores,measurement_seconds=seconds,cpu_pressure=(C/'cpu.pressure').read_text(),memory_current=int((C/'memory.current').read_text()),memory_max=(C/'memory.max').read_text().strip())
(ROOT/'operations/scale_allcores_20261207'/(sys.argv[1]+'.cpu_sample.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
