#!/usr/bin/env python3
"""Full five-epoch SFT; resume only this cohort's own interrupted checkpoint."""
import argparse
import subprocess
import sys
import time
import yaml
from common import *
from stages import verify_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', required=True, choices=['query', 'taskset'])
    parser.add_argument('--cohort', required=True, type=int)
    args = parser.parse_args()
    root = stage_root(args.domain, args.cohort)
    if (root / 'TRAINED.json').exists():
        return
    if (root / 'TRAINING_REVIEW.json').exists():
        raise RuntimeError('Training requires review; automatic relaunch held')
    final_state = root / 'model/trainer_state.json'
    if final_state.exists():
        saved = read(final_state)
        if saved.get('epoch') == 5 and saved.get('global_step') == saved.get('max_steps'):
            verify_training(args.domain, args.cohort)
            return
    config = yaml.safe_load((root / 'training.yaml').read_text())
    assert config['model_name_or_path'] == BASE and config['num_train_epochs'] == 5
    assert config['finetuning_type'] == 'full'
    checkpoints = sorted((root / 'model').glob('checkpoint-*'),
                         key=lambda path: int(path.name.split('-')[-1]), reverse=True)
    for checkpoint in checkpoints:
        if (checkpoint / 'trainer_state.json').exists():
            config['resume_from_checkpoint'] = str(checkpoint)
            break
    active = root / 'training.active.yaml'
    active.write_text(yaml.safe_dump(config, sort_keys=False))
    cmd = [TRAIN_PY, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
           '--nproc_per_node=4', TRAIN_ENTRY, str(active)]
    atomic(root / 'training_execution.json', dict(command=cmd, base_model=BASE,
        resume_from_checkpoint=config['resume_from_checkpoint'], at=time.time()))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    try:
        verify_training(args.domain, args.cohort)
    except Exception as exc:
        atomic(root / 'TRAINING_REVIEW.json', dict(error=str(exc), at=time.time()))
        raise


if __name__ == '__main__':
    main()
