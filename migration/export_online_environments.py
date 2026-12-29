#!/usr/bin/env python3
"""Add the CPU TaskSet online environments without refreshing historical exports."""
from concurrent.futures import ThreadPoolExecutor
import json

from export_environments import REPO, export

ENVIRONMENTS = {
    'bl_taskset_lolbo': '/root/data/cys/baseline/envs/bl_taskset_lolbo',
    'taskset_eval': '/root/data/cys/conda_envs/taskset_eval',
}


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        additions = list(pool.map(export, ENVIRONMENTS.items()))
    if any(r.get('error') for r in additions):
        raise SystemExit('Online environment export failed; index left unchanged.')
    index = REPO/'environments/index.json'
    records = json.loads(index.read_text())
    records = [r for r in records if r['name'] not in ENVIRONMENTS] + additions
    index.write_text(json.dumps(records, indent=2)+'\n')
    print(f'Added {len(additions)} environment exports; historical exports preserved.')


if __name__ == '__main__':
    main()
