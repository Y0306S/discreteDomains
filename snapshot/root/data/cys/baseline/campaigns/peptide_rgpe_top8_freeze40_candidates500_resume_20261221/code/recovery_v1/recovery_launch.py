from guard import ROOT, HERE, verify
manifest = verify()
import subprocess
import sys
task = sys.argv[sys.argv.index('--task')+1]
if task not in manifest['tasks']:
    raise ValueError('Task outside reviewed recovery scope')
original_popen = subprocess.Popen


def popen(command, *args, **kwargs):
    if isinstance(command, list) and str(ROOT/'code/worker.py') in command:
        command = list(command)
        command[command.index(str(ROOT/'code/worker.py'))] = str(HERE/'recovery_worker.py')
    return original_popen(command, *args, **kwargs)


subprocess.Popen = popen
import launch
launch.main()
