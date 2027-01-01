# discreteDomains

Code and server migration kit for the **peptide** and **query-plan** experiments,
captured from the working server, including the December online protocols added on 29 December 2026.

The repository includes locally modified experiment implementations, training
and evaluation scripts, SQL workloads, configuration, environment exports,
baseline implementations and upstream licenses. Model weights, large training
histories, database contents and environment binaries have a separate transfer
plan. **A Git clone alone does not contain those experiment inputs.**

## Where to start

| Item | Location |
| --- | --- |
| Server migration steps | [docs/MIGRATION.md](docs/MIGRATION.md) |
| Exact query BOLT starting pools and VAE service manifests | [docs/QUERY_CAMPAIGN_INPUTS.md](docs/QUERY_CAMPAIGN_INPUTS.md) |
| Stock-Qwen + frozen-FSBO query recovery, launch and migration | [docs/QUERY_STOCK_QWEN_RECOVERY.md](docs/QUERY_STOCK_QWEN_RECOVERY.md) |
| December online protocols, SemanticOPT diagnosis and cohort artifacts | [docs/ONLINE_EXPERIMENTS.md](docs/ONLINE_EXPERIMENTS.md) |
| Query online VAE + FSBO + ORPO/RL updates: required protocol and implementation gaps | [docs/QUERY_ONLINE_ADAPTATION.md](docs/QUERY_ONLINE_ADAPTATION.md) |
| Experiment versions and commands | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Optional adaptive query FSBO: decoded-plan ranking, uniqueness and radius updates | [docs/QUERY_ADAPTIVE_FSBO.md](docs/QUERY_ADAPTIVE_FSBO.md) |
| Final models, method mapping and Hugging Face transfer | [docs/MODELS.md](docs/MODELS.md) |
| Peptide initialization: 100 feasible measured samples per task | [docs/PEPTIDE_INITIALIZATION.md](docs/PEPTIDE_INITIALIZATION.md) |
| Baseline methods, environments, payloads and acceptance gates | [docs/BASELINES.md](docs/BASELINES.md) |
| Python/CUDA/PostgreSQL environments | [environments/README.md](environments/README.md) |
| Original source layout | [snapshot/root](snapshot/root) |
| File hashes, upstream commits, symlinks | [migration/inventory](migration/inventory) |
| Restore, package and transfer tools | [migration](migration) |
| Verification performed here | [docs/VALIDATION.md](docs/VALIDATION.md) |
| Convergence plots and average ranks for query, peptide, ML and TaskSet | [plots/README.md](plots/README.md) |

The `snapshot/` tree mirrors the original absolute paths. For example,
`snapshot/root/data/cys/llmoptimizer_benchmark/tools/query_fsbo_model.py`
restores to `/root/data/cys/llmoptimizer_benchmark/tools/query_fsbo_model.py`.
This preserves the path assumptions and checksum identities in existing runs.
Work from the restored copy when running experiments; do not run controllers
directly from the Git snapshot.

The December online/continual campaigns and later completed baselines are mapped
in [ONLINE_EXPERIMENTS.md](docs/ONLINE_EXPERIMENTS.md). Their code, cohort order,
training/generation/evaluation controllers, recipes and dependency inventories
are included. Full histories and each deployed cohort model remain separate
Hugging Face artifacts; recorded local weights are not proof of upload.

The historical target-loss-gated peptide version is
`/root/data/logs/peptide_target_loss_gate_20round_max2_test10_20261119`.
The newer feasibility-search version is
`/root/data/logs/peptide_fsbo_feasible_search_20261122`; both are preserved.
The historical VAE80 query version is
`/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117`.
Their parent experiments, ORPO/RL preparation, warm-start training, baseline
implementations and analysis scripts are included with their original names.

Eight shared-helper files had embedded API credentials replaced with
environment-variable lookups in this copy. See `.env.example` and the
`sanitized` entries in `migration/inventory/sources.json`. The production
source files were not edited. Existing historical status files, hostnames,
process IDs and validation reports are provenance, not new-server readiness.

## Local checks

```bash
python migration/verify_snapshot.py
python migration/restore_layout.py --destination /tmp/discreteDomains-preview
```

For a new server, follow the migration guide before running the experiments.
The original scientific budgets, splits and checkpoint identities are retained;
hardware assignments and local service credentials must be provisioned there.

## Third-party code

Upstream licenses remain beside their respective source trees. Original Git
remotes and commit IDs are recorded in `migration/inventory/upstream.json`.
The source includes local modifications beyond those upstream commits; the
snapshot hashes identify the files preserved here. No new blanket license is
applied to third-party code or research data.
