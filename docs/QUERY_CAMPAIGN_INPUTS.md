# Restore the query campaign starting pools

The saved author-VAE BOLT baseline and online BOLT cohorts 2–4 need inputs that
were excluded from the code-only snapshot. Their exact originals are now in
[the Hugging Face migration bundle](https://huggingface.co/datasets/shansoround/discrete-domains-results/tree/main/migration/query-campaign-inputs-20261230-v1).
The Git manifest
[`query-campaign-inputs.json`](../migration/inventory/query-campaign-inputs.json)
pins an immutable HF revision, archive SHA-256, individual file hashes and
original destination paths. A moving HF `main` is not used by the restore tool.

## Contents and experiment identities

| Manifest name | Saved experiment | Initialization |
| --- | --- | --- |
| `author200` | `query_bolt_authorvae_test200_total800_after_rgpe_20261202` | Shared measured30 + its original validated extra20, all200 queries |
| `cohort2` | `bolt_online_cumulative50_qwen35_20261222/cohort2/query/evaluation` | Shared measured30 + cohort2's generated/labelled-random20 |
| `cohort3` | Same parent, `cohort3/query/evaluation` | Shared measured30 + cohort3's own extra20 |
| `cohort4` | Same parent, `cohort4/query/evaluation` | Shared measured30 + cohort4's own extra20 |

The bundle contains 13 JSON files: the frozen measured pool, four additional20
pools, four VAE service manifests, three pinned random-fallback policies, and
the author-baseline deployment record. Its compressed size is about660KiB
(13.6MiB uncompressed). The shared frozen pool contains all200 tasks; each
cohort selects its original50. The additional pools remain **unevaluated**.
These files do not contain completed continuation histories.

The preserved budget is **30 reused measured starts +20 fresh starting
evaluations +750 BOLT evaluations =800 observations per query**,75 batches10
after initialization. Do not generate replacements for missing starts, swap
cohort pools or count the extra20 as already measured. The author VAE is pinned
to SHA-256
`83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1`.
The historical VAE80 experiments retain their separate identities.

## Restore on the destination

First restore the Git source layout using [MIGRATION.md](MIGRATION.md). From the
repository root, use a Python environment with `huggingface_hub` installed:

```bash
# Download the immutable archive, verify it and preview missing files.
python migration/query_campaign_inputs.py restore --destination /

# Copy the verified inputs to their original paths on the destination.
python migration/query_campaign_inputs.py restore --destination / --apply

# Check the selected recipe, every pinned dependency, and pool provenance.
python migration/query_campaign_inputs.py check --campaign cohort2
```

`--campaign` can be `author200`, `cohort2`, `cohort3` or `cohort4`; omit it to
check all four. A successful input check checks bytes and structural provenance,
not live SQL/VAE health. It reports whether the local service-token file exists
without reading or printing its contents. Check failures list missing or changed
paths, including the separately restored checkpoint and source files.

For an offline transfer, copy `query-campaign-inputs.tar.gz` from the pinned
HF directory and pass `--archive /path/to/query-campaign-inputs.tar.gz` to
`restore`. This path needs only Python's standard library. A staged restore can
use `--destination /tmp/query-inputs-preview`; its absolute-path source imports
are intended to execute after restoration to `/`, not from the staging tree.

The restore validates the archive digest, member list, individual hashes and
all destination conflicts before copying. It rejects archive links/path escapes
and symlink destinations, never overwrites differing files, and can be repeated
when the existing files match. It does not start workers or change recipes.

## VAE service setup

The service manifests contain endpoint URLs and a **token-file path**, not the
old token. Create a fresh private token on the destination if it does not yet
exist, and give the same token to the VAE service on its host:

```bash
python - <<'PY'
import os
from pathlib import Path
import secrets
p = Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/services/token')
p.parent.mkdir(parents=True, exist_ok=True)
if not p.exists():
    with os.fdopen(os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
        f.write(secrets.token_urlsafe(48) + '\n')
PY
```

The captured author200 pool uses localhost ports24300–24347. The online cohort
pools use28300–28347. Expose the listed ports on each evaluation host through
your destination's services/tunnels. These48 endpoint entries record the old
deployment; they are not evidence of48 running services on a new machine.
If your canary used a different port, its success does not make these pool URLs
reachable. The cohort runtime also probes one of these28300-series ports
directly. Configure the destination topology before launching its workers.

The captured service entry point is
`/root/data/cys/llmoptimizer_benchmark/tools/query_vae_service.py`. Its CLI needs
`--gpu`, `--cpu`, `--port`, `--token-file`, and `--native`; `--native` points to
`/root/data/cys/logs/query_train800_author_fixed_20261004/native`. Select a GPU,
CPU and port from the destination allocation. The service validates the author
checkpoint and exposes `/health` and authenticated `/inference`.

Retain the exact service manifests when reproducing the saved recipe because
they are pinned inputs. Changing their URLs, file paths, allocation or runtime
code requires a recorded destination configuration/new run identity with
matching pins. Do not resume an existing journal under silently changed hashes.
Machine SSH keys and service-token contents are not published.

## Admission checks

After the input check, restore the checkpoint, native workload/codec sources,
Python environments and IMDb/pg_hint_plan resources described in the migration
guide. Run the selected campaign's destination preflight and the real SQL and
VAE encode/decode canaries. The cohort `preflight.py` validates all50 task pools
without SQL; it uses the environment with the restored native codec.

Use the cohort's `runtime.py`, which sets `run_lolbo.ROOT` to the evaluation
directory and isolates task failures. The copied `code/run_lolbo.py` is an
internal module: invoking its inherited controller directly uses older
assumptions and the wrong recipe directory. Follow the cohort README after
preparing its destination allocation and database readiness records.

To recapture the same inputs on a source host, use
`python migration/query_campaign_inputs.py capture --output /outside/git/new-bundle`.
It checks original recipe/pool hashes and provenance, scans the explicit JSON
payloads for credentials, and excludes tokens, model weights, DB contents,
journals and generated runtime state. This does not publish a new HF revision
or change the Git manifest automatically.

## Verification on the source

The [validation record](../migration/inventory/query-inputs-validation.json)
records an actual download from the pinned HF revision and an isolated restore
with all source/recipe/checkpoint dependencies staged. All four recipes passed
their pins after restore, and a second restore was idempotent. The native query
codec accepted the original30 and additional20 starts for all200 author-baseline
tasks and each online50-task cohort. These overlap in task IDs; they are four
recipe checks, not350 distinct tasks. Eight tests cover corrupt/unsafe archives,
destination conflicts, secret exclusion, pool provenance and missing dependency
catalog entries. No SQL or model inference was performed by these checks.
