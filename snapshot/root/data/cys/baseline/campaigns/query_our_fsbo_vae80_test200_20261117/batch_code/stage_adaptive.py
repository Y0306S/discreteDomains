"""Stage a fresh paused adaptive campaign; never copy SQL journals or launch work.

Run from the restored source layout. Native dependencies and matching model assets
remain external inputs. Shared inference services are reused, not restarted.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

from adaptive_fsbo_policy import Settings


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def stage(source, destination, pool_size=128):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    settings = Settings(pool_size=pool_size)
    if destination.exists():
        raise ValueError('Destination must be new; existing campaigns cannot be overwritten')
    if destination == source or source in destination.parents:
        raise ValueError('Stage beside the source, not inside it')
    recipe = json.loads((source/'batch_recipe.json').read_text())
    policy = json.loads((source/'batch_policy.json').read_text())
    resources = json.loads((source/'resources.json').read_text())
    frozen = json.loads((source/'pools/batch10_frozen_pool.json').read_text())
    old_identity = json.loads((source/'pools/batch10_identity.json').read_text())
    if digest(source/'pools/batch10_frozen_pool.json') != old_identity['sha256']:
        raise ValueError('Frozen pool digest mismatch')
    if frozen['recipe_sha256'] != digest(source/'batch_recipe.json'):
        raise ValueError('Frozen pool recipe mismatch')
    if set(frozen['tasks']) != set(recipe['tasks']):
        raise ValueError('Frozen pool task mismatch')
    from method import validate_pool
    from single_method import best
    for task, rows in frozen['tasks'].items():
        validate_pool(task, rows, recipe['warm_start']['count'])
    # Keep model pins and VAE80 normalization together. No new model is implied.
    fsbo = json.loads(Path(recipe['fsbo_recipe']).read_text())
    if fsbo['representation'] != 'finetuned_train80_VAE_posterior_mean_64':
        raise ValueError('This variant expects the matching VAE80/FSBO assets')
    for field, pin in [('vae_checkpoint', 'vae_sha256'), ('fsbo_weights', 'fsbo_weights_sha256')]:
        if digest(fsbo[field]) != fsbo[pin]:
            raise ValueError('Model checkpoint digest mismatch: '+field)
    for path, pin in fsbo['pinned_files'].items():
        if digest(path) != pin:
            raise ValueError('Model dependency digest mismatch: '+path)
    recipe['name'] = destination.name
    recipe['fsbo_recipe'] = str(destination/'fsbo_recipe.json')
    recipe['adaptive_fsbo'] = dict(enabled=True, **asdict(settings))
    fsbo['trust_region'] = 'adaptive_query_fsbo_v1_persisted_valid_novel_and_outcome_feedback'
    fsbo['stall_policy'] = 'five_failed_ten_outcome_blocks_shrink_three_successful_expand'
    fsbo['acquisition'] = 'decode_validate_deduplicate_reencode_joint_TS_unique_plan_rows'
    fsbo['decoded_pool_size'] = settings.pool_size
    fsbo['max_decoder_probes'] = settings.max_probes
    destination.mkdir(parents=True)
    (destination/'PAUSE').write_text('Staged only. Validate dedicated resources and live integration before running.\n')
    shutil.copytree(source/'batch_code', destination/'batch_code',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write(destination/'batch_recipe.json', recipe)
    write(destination/'fsbo_recipe.json', fsbo)
    write(destination/'batch_policy.json', policy)
    write(destination/'resources.json', resources)
    recipe_hash = digest(destination/'batch_recipe.json')
    imported = dict(frozen, recipe_sha256=recipe_hash,
                    provenance=dict(source=str(source), source_pool_sha256=old_identity['sha256'],
                                    measurements_reused=True, new_SQL_calls=0))
    write(destination/'pools/batch10_frozen_pool.json', imported)
    write(destination/'pools/batch10_identity.json',
          dict(sha256=digest(destination/'pools/batch10_frozen_pool.json')))
    for task, rows in frozen['tasks'].items():
        write(destination/'warm30/runs'/task/'complete.json', dict(
            recipe_sha256=recipe_hash, policy_sha256=digest(destination/'batch_policy.json'),
            stage='warm30', task=task, attempts=len(rows), rows=rows,
            best_runtime=best(rows), status='complete', imported_from=str(source)))
    write(destination/'staging.json', dict(status='paused_unvalidated', source=str(source),
        source_recipe_sha256=digest(source/'batch_recipe.json'), adaptive_settings=asdict(settings),
        shared_resources_need_review=True, new_SQL_calls=0, copied_optimization_journals=0))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--pool-size', type=int, default=128)
    args = parser.parse_args()
    print(stage(args.source, args.destination, args.pool_size))


if __name__ == '__main__':
    main()
