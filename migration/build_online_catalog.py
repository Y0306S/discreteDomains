#!/usr/bin/env python3
"""Index saved cohort model identities and verified HF receipts, excluding tensors."""
import datetime as dt
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = Path('/root/data/cys/baseline/campaigns')


def load(path):
    return json.loads(path.read_text())


def main():
    root = BASE/'bolt_online_cumulative50_qwen35_20261222'
    receipts = []
    receipt_paths = list((root/'overnight/backups').glob('*/hf_publication.json'))
    receipt_paths += [root/'query_handoff_20261223/hf_publication.json']
    for directory in [Path('/root/data/query-bolt-authorvae-publication-20261207'),
                      Path('/root/data/peptide-bolt-warm250-publication-20261208')]:
        receipt_paths += list(directory.glob('*publication.json'))
    for path in sorted(set(receipt_paths)):
        if not path.exists():
            continue
        record = load(path)
        receipts.append(dict(source=str(path), receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             **{k:record[k] for k in ['repo_id', 'repo', 'prefix', 'revision', 'url', 'verified', 'status']
                                if k in record}))
    models = []
    for path in sorted((root/'overnight/stages').glob('*/train*/TRAINED.json')):
        record = load(path)
        models.append(dict(kind='cumulative_llm', source=str(path),
            identity={k:record[k] for k in ['domain', 'training_tasks', 'epoch', 'global_step',
                'weights_sha256', 'model', 'base_model', 'prepared_sha256', 'tensors_verified'] if k in record},
            publication='Local identity only; results-stage receipts do not establish model-tensor publication.'))
    fsbo = BASE/'fsbo_continual50_random50_query_peptide_20261208'
    for path in sorted(fsbo.glob('*/training_after*/manifest.json')):
        record = load(path)
        weights = path.parent/'weights'
        digest = hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None
        models.append(dict(kind='continual_fsbo', source=str(path), weights=str(weights), weights_sha256=digest,
            identity={k:record[k] for k in ['domain', 'after_group', 'parent_weights_sha256',
                'source_corpus_sha256', 'vae_sha256', 'steps', 'config_sha256',
                'source_replay', 'future_cohort_data_used'] if k in record},
            publication='Local weights and identity; no model-upload receipt inferred.'))
    # First-cohort models precede the automatic train100/train150 stages.
    training = root/'round1/training'
    verification = training/'completion_verification.json'
    for domain, record in load(verification)['domains'].items():
        config = load(training/(domain+'.json'))
        generation_identity = root/f'cohort2/{domain}/generation/identity.json'
        deployed = load(generation_identity) if generation_identity.exists() else {}
        models.append(dict(kind='first_cohort_llm', source=str(verification),
            identity=dict(domain=domain, training_tasks=50, base_model=config['model_name_or_path'],
                          model=config['output_dir'], verification=record,
                          generation_identity=str(generation_identity),
                          deployed_weights_sha256=deployed.get('weights_sha256'),
                          training_config_sha256=hashlib.sha256((training/(domain+'.json')).read_bytes()).hexdigest()),
            publication='Finite-tensor verification only; not an HF model-upload receipt.'))
    output = dict(captured_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  results_repository='shansoround/discrete-domains-results',
                  receipts=receipts, cohort_models=models,
                  required_first_cohort_provenance=str(root/'round1/manifest.json'),
                  note='Receipt fields are recorded from the existing verified uploader outputs, not newly reverified '
                       'over the network by this inventory. Full tensors, histories, initializations and runtime '
                       'checkpoints remain external. Model identities are not claims of HF model publication.')
    target = REPO/'migration/inventory/online-artifacts.json'
    target.write_text(json.dumps(output, indent=2, sort_keys=True)+'\n')
    print(f'Indexed {len(models)} cohort model identities and {len(receipts)} publication receipts.')


if __name__ == '__main__':
    main()
