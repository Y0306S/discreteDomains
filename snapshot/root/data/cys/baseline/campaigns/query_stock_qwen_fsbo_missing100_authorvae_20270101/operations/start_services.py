"""Start this campaign's stock-model replicas and frozen author VAE services."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from qwen_inference_transport import model_identity
from query_protocol import atomic

DEPLOYMENT = json.loads((ROOT/'deployment.json').read_text())
TRAIN_PY = DEPLOYMENT['gpu_python']
QUERY_PY = DEPLOYMENT['query_python']
TOOLS = Path('/root/data/cys/llmoptimizer_benchmark/tools')
NATIVE = '/root/data/cys/logs/query_train800_author_fixed_20261004/native'


def live(receipt):
    try:
        stat = Path(f"/proc/{receipt['pid']}/stat").read_text().rsplit(')', 1)[1].split()
        return stat[0] != 'Z' and stat[19] == receipt['start_ticks']
    except (KeyError, FileNotFoundError):
        return False


def start(name, command, env):
    path = ROOT / 'services' / (name + '.process.json')
    if path.exists() and live(json.loads(path.read_text())):
        return json.loads(path.read_text())
    with (ROOT / 'logs' / (name + '.log')).open('ab', buffering=0) as log:
        proc = subprocess.Popen(command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    stat = Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')', 1)[1].split()
    receipt = dict(pid=proc.pid, start_ticks=stat[19], name=name, command=command,
                   at=time.time())
    atomic(path, receipt)
    return receipt


def main():
    env = dict(os.environ, PYTHONPATH=str(ROOT/'query_deps'),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    recipe = json.loads((ROOT / 'recipe.json').read_text())
    identity = model_identity(recipe['models']['orpo']['checkpoint'], None)
    for stage in ['warm_start', 'orpo']:
        recipe['models'][stage]['identity'] = identity
    if not (ROOT/'services/recipe_frozen.json').exists():
        atomic(ROOT/'recipe.json', recipe)
    else:
        assert json.loads((ROOT/'recipe.json').read_text()) == recipe
    receipts = []
    for index, placement in enumerate(DEPLOYMENT['qwen']):
        config = dict(name=f'stock-qwen-{index}', base=identity['base'], adapter=None,
                      identities=[identity], memory_gib=48, gpu=placement['gpu'],
                      cpus=placement['cpus'], port=22100+index,
                      max_input_tokens=32768, max_new_tokens=1024,
                      prompt_cache=dict(enabled=False))
        path = ROOT/'services'/f'qwen-{index}.json'
        atomic(path, config)
        receipts.append(start(f'qwen-{index}', [TRAIN_PY, str(ROOT/'code/qwen_inference_server.py'),
                               'replica', '--config', str(path)], env))
    for index, placement in enumerate(DEPLOYMENT['vae']):
        receipts.append(start(f'vae-{index}', [QUERY_PY, str(TOOLS/'query_vae_service.py'),
            '--gpu', str(placement['gpu']), '--cpu', str(placement['cpu']), '--port', str(22120+index),
            '--token-file', str(ROOT/'services/token'), '--native', NATIVE,
            '--memory-fraction', '0.04'], dict(env, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                             OPENBLAS_NUM_THREADS='1')))
    print(json.dumps(receipts), flush=True)


if __name__ == '__main__':
    main()
