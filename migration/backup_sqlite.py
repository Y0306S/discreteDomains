#!/usr/bin/env python3
"""Make consistent SQLite backups; no oracle, workload pause or training."""
import argparse
import hashlib
import json
import datetime
from pathlib import Path
import sqlite3


def discover(campaign):
    """Known experiment journals, including flat BOLT and SemanticOPT runs."""
    return sorted({p for pattern in (
        '*/runs/*/runtime.sqlite', 'runs/*/runtime.sqlite',
        '*/runs/*/observations.sqlite', 'runs/*/observations.sqlite',
    ) for p in campaign.glob(pattern)})


def backup(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name+'.partial')
    if temporary.exists():
        raise FileExistsError(temporary)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        with sqlite3.connect(source.as_uri()+'?mode=ro', uri=True, timeout=120) as src:
            with sqlite3.connect(temporary) as dst:
                src.backup(dst, pages=512, sleep=.1)
                result = dst.execute('PRAGMA quick_check').fetchall()
                if result != [('ok',)]:
                    raise RuntimeError(str(result))
        with temporary.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return dict(source=str(source), sha256=digest,
                started_at=started,
                completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    campaign=args.campaign.resolve();output=args.output.resolve()
    if output==campaign or campaign in output.parents:
        raise SystemExit('Backups must be outside the campaign.')
    sources=discover(campaign)
    print(f'{len(sources)} runtime journals in {campaign}')
    if not args.apply:
        print('Preview only. Add --apply to use the SQLite online backup API.')
        return
    manifest=[]
    for source in sources:
        target=output/source.relative_to(campaign)
        record = backup(source, target)
        record['backup'] = str(target.relative_to(output))
        manifest.append(record)
    output.mkdir(parents=True,exist_ok=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Backed up {len(manifest)} journals. A running campaign may advance after this snapshot.')


if __name__=='__main__':
    main()
