"""Validate the additive recovery amendment and every original dependency."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT/'code')]


def verify():
    from runtime import verify_pins
    verify_pins()
    manifest = json.loads((HERE/'manifest.json').read_text())
    for path, expected in manifest['files'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Recovery amendment changed: '+path)
    return manifest
