from pathlib import Path
import sys,importlib.util
N=Path(__file__).resolve().parent;R=N.parents[1];sys.path.insert(0,str(R))
from common import *
spec_module=importlib.util.spec_from_file_location('ram_copier',R/'operations/warm50_launch_20261203/copy_database.py');copier=importlib.util.module_from_spec(spec_module);spec_module.loader.exec_module(copier)
copier.OUT=N/'copy';copier.OUT.mkdir(exist_ok=True)
spec=load(N/'replacement_spec.json')
assert memory_headroom(resources())>25
result=copier.provision(spec);atomic(N/'database_100.json',result)
