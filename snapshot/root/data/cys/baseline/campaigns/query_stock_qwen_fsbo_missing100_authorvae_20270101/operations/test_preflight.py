"""Run recovery invariants and save a source-specific success receipt."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from query_protocol import atomic,digest

if __name__=='__main__':
    result=subprocess.run([sys.executable,'-m','unittest','test_recovery','-v'],cwd=ROOT/'code')
    atomic(ROOT/'evidence/tests.json',dict(passed=result.returncode==0,
        command=[sys.executable,'-m','unittest','test_recovery','-v'],
        source_hashes={str(p):digest(p) for p in (ROOT/'code').glob('*.py')},at=time.time()))
    raise SystemExit(result.returncode)
