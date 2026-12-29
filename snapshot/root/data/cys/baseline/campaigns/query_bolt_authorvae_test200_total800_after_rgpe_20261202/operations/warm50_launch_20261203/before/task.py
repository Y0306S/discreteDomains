"""Run the unchanged BOLT/LOLBO implementation in an isolated author-VAE root."""
import argparse
import sys
import urllib.request
from common import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('--max-rounds', type=int)
    args = parser.parse_args()
    cfg = verify()
    assert args.task in cfg['tasks']
    sys.path.insert(0, str(ROOT/'code'))
    import run_lolbo as runner
    runner.ROOT = ROOT
    manifest = load(cfg['vae_pool'])
    # Validate the actual service identity before any encode/decode/SQL.
    endpoint = manifest['workers'][int(os.environ.get('QUERY_LOLBO_VAE_OFFSET', '0')) % len(manifest['workers'])]['url']
    with urllib.request.urlopen(endpoint+'/health', timeout=120) as response:
        health = json.load(response)
    if health['checkpoint_sha256'] != cfg['vae_sha256']:
        raise RuntimeError('Endpoint checkpoint does not match author-VAE treatment')
    atomic(ROOT/'runs'/args.task/'service_identity.json', dict(endpoint=endpoint, health=health,
           recipe_sha256=sha(ROOT/'recipe.json'), host=socket.gethostname(), db_port=os.environ['DB_PORT']))
    from random_feasible_fallback import install
    install(runner, args.task, ROOT)
    start = time.time()
    atomic(ROOT/'runs'/args.task/'execution_start.json', dict(task=args.task, started=start))
    try:
        runner.run_task(args.task, max_rounds=args.max_rounds)
    finally:
        atomic(ROOT/'runs'/args.task/'execution_segment.json', dict(task=args.task,
               start=start, end=time.time(), wall_seconds=time.time()-start))


if __name__ == '__main__':
    main()
