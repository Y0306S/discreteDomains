# ML, Taskset, query and peptide results on Hugging Face

Destination: public dataset
<https://huggingface.co/datasets/shansoround/discrete-domains-results>.
The repository has been created. The authoritative completion record is
`/root/data/discreteDomains-results/hf-results-publication.json`, written only
after remote archive hashes, sizes and the downloaded index are verified.
Capture or upload progress alone is not proof of complete publication.

```bash
cd /root/discreteDomains
python migration/hf_results.py prepare
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_PROGRESS_BARS=1 \
  python migration/hf_results.py upload \
  --repo-id shansoround/discrete-domains-results
```

For a single persistent capture-and-upload job, use
`python migration/publish_results.py --repo-id shansoround/discrete-domains-results`
with the same endpoint environment variable. It holds an exclusive lock and
writes `publisher-status.json` under `/root/data/discreteDomains-results`.
On the source host it waits for the already running capture through a Linux
process descriptor, then resumes any uncaptured roots and uploads automatically.

Preparation uses the code inventory's query and peptide campaign, log and
report roots, plus the current SemanticOPT query campaign. It includes measured
histories, trajectories, feature arrays, report figures, text logs, recipes and
consistent SQLite observations. Historical per-task tarballs contribute their
JSON/text result records, excluding their intermediate model checkpoints.
Model banks, trained weights, runtime service credentials, raw PostgreSQL
directories and environment binaries are separate artifacts.

Each root becomes a compressed archive. `results-index.json` records original
root paths, capture start/end times, sizes, SHA256 and file counts. Every archive
contains `capture-manifest.json` with file hashes, original archive references
and exclusions. File paths inside an archive are relative to its recorded root.
Inspect the manifests before restoring to original paths. Do not extract over
an active campaign. PostgreSQL data and environment archives require the
separate procedures in [MIGRATION.md](MIGRATION.md).

SQLite uses the online backup API and each copy passes `PRAGMA quick_check`.
Other files are captured independently. A live BOLT campaign can advance during
capture, so this dataset is a partial observation snapshot, not an atomic
resume boundary. Exact continuation needs a matching journal, pool, saved state,
recipe and source identity captured at a coordinated checkpoint boundary.
Do not interpret old PIDs/status files as evidence of a running destination job.

The dataset uploader checks local archive hashes again, uploads to the configured
destination, verifies remote LFS SHA256/size at an immutable revision and
downloads the index for equality verification. Credentials are supplied by the
existing Hugging Face login. The user authorized HF Mirror as the transport;
use the official endpoint if the destination server can access it.

Model weights use separate repositories and revision receipts described in
[MODELS.md](MODELS.md). GitHub contains the code, prompts, recipes, deployment
tools and small comparison tables.

## December publication index

The [online artifact catalog](../migration/inventory/online-artifacts.json) links
existing verified receipts at immutable revisions for later query BOLT, peptide
warm250 BOLT and cumulative query/TaskSet stages. It records saved receipt evidence;
this source update does not reupload tensors or claim every new artifact complete.
Full checkpoint weights use separate model repositories. See
[ONLINE_EXPERIMENTS.md](ONLINE_EXPERIMENTS.md) for exact budget, source/fallback,
cohort and partial-run interpretation.

## Expanded result coverage on 29 November

The original dataset snapshot covered query and peptide. ML and Taskset are
being added to separate folders of the same dataset, preserving the
existing verified revision. `migration/inventory/results-coverage.json` lists
the discovered source roots; it describes scope, not upload completion.

The expanded scope includes ML baseline campaigns and the ORPO/ORPO+RL/FSBO
campaign, Taskset baseline and trained/stock-Qwen campaigns, benchmark histories,
per-task observations, archived result records, training/evaluation histories,
timing evidence and all discovered domain report folders. Parquet and Arrow
result tables are included. Downloaded raw image datasets, installed runtimes,
credentials and intermediate model checkpoints remain outside result archives.
The final ML report uses 120 tasks and the Taskset stock-Qwen comparison uses
200 tasks. Their reporting cutoffs do not truncate the underlying saved histories.
Historical/superseded campaigns keep their original names and are not relabeled
as current validated results.

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  HF_HUB_DISABLE_PROGRESS_BARS=1 python migration/publish_results.py \
  --repo-id shansoround/discrete-domains-results --scope ml-taskset \
  --prefix ml-taskset --state /root/data/discreteDomains-results-ml-taskset
```

An initial report-only snapshot uses `--reports-only`, prefix
`ml-taskset-reports` and state directory
`/root/data/discreteDomains-results-ml-taskset-reports`. The 73 discovered report
folders include convergence, per-task curves, average rank, runtime and audit
tables. Some reports use different historical cohorts/cutoffs; their READMEs
and manifests preserve those distinctions.

Additional peptide folders omitted by the original query/peptide inventory are
captured with `--scope query-peptide-supplement`, prefix
`query-peptide-supplement` and a separate state directory. Existing original
query/peptide capture continues independently. Each section has its own index,
capture times, verified revision and receipt. No single receipt proves all four
domains complete: check each section's publication receipt and source coverage.
