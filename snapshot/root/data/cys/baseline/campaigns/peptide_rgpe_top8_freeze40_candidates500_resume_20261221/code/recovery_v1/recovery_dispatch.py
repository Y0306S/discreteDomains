from guard import ROOT, HERE, verify
manifest = verify()
import subprocess
import sys
import dispatch
original_popen = subprocess.Popen


def popen(command, *args, **kwargs):
    if (isinstance(command, list) and str(ROOT/'code/launch.py') in command
            and '--task' in command
            and command[command.index('--task')+1] in manifest['tasks']):
        command = list(command)
        command[command.index(str(ROOT/'code/launch.py'))] = str(HERE/'recovery_launch.py')
    return original_popen(command, *args, **kwargs)


subprocess.Popen = popen
if sys.argv[sys.argv.index('--host')+1] == 'Controller':
    import controller_dispatch
    dispatch.original_memory_available = dispatch.memory_available
    dispatch.memory_available = controller_dispatch.memory_available
dispatch.main()
