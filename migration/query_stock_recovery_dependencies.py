#!/usr/bin/env python3
"""Recreate the query helper-package links using the restored query environment."""
import argparse
from importlib import metadata,util
import json
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,default=Path(
        '/root/data/cys/baseline/campaigns/query_stock_qwen_fsbo_missing100_authorvae_20270101'))
    args=parser.parse_args()
    catalog=json.loads((REPO/'migration/inventory/query-stock-recovery-20270101.json').read_text())
    links=[]
    for module,record in catalog['helper_packages'].items():
        version=metadata.version(record['distribution'])
        if version!=record['version']:
            raise ValueError(f'{module}: expected {record["version"]}, installed {version}')
        spec=util.find_spec(module)
        if not spec or not spec.submodule_search_locations:raise ImportError(module)
        links.append((args.campaign/'query_deps'/module,Path(next(iter(spec.submodule_search_locations))).resolve()))
    for target,source in links:
        if target.exists() and target.resolve()!=source:
            raise ValueError('Refusing to replace existing dependency: '+str(target))
        if target.is_symlink() and not target.exists():raise ValueError('Broken dependency link: '+str(target))
    for target,source in links:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source,target_is_directory=True)
    print('Verified helper versions and prepared',len(links),'package links.')


if __name__=='__main__':main()
