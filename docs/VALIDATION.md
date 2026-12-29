# Migration validation

## December online source publication on29December2026

- The source verifier passed34343 file hashes, ten required historical entry
  points and16 environment exports. The scoped December collector captured1797
  source/configuration files and recorded external artifacts separately. Python
  syntax checks passed for every captured Python file. Credential-pattern review
  found no credentials to publish; local Ollama placeholder keys and prose
  `authorization` fields are not authentication secrets.
- Twenty-two CPU tests passed:16 cumulative controller tests, query and TaskSet
  durable-generation/fallback tests, three SemanticOPT measurement/batch recovery
  tests, and one new read-only proposal-audit test. These cover cohort barriers,
  base-model training identity, label censoring, GPU-stage serialization,
  independent upload failures, novelty/cap handling, journal replay and preserving
  unknown oracle outcomes. They make no production inference or oracle calls.
- The first TaskSet generation check exposed a stale captured dependency:
  `mindware.components.optimizers.transfer_hpo.schema`. Capturing the matching
  original TaskSet code and its CPU environments resolved it. Query and TaskSet
  generation checks use separate processes to avoid cross-domain import caches.
- Existing uncommitted migration uploader changes were preserved outside this
  source-publication commit. Live campaign sources, model weights and workloads
  were not edited or restarted. No new GPU/SQL end-to-end run or model-tensor
  upload was performed by these source checks.

After restoring the layout and artifacts, run the cumulative tests from
`bolt_online_cumulative50_qwen35_20261222/overnight`:

```bash
PYTHONDONTWRITEBYTECODE=1 /root/data/cys/envs/bolt_clean_venv/bin/python -m unittest test_controller test_generation.GenerationTests.test_query_cap200_shared30_exclusion_random_fill_and_journal_resume
PYTHONDONTWRITEBYTECODE=1 /root/data/cys/baseline/envs/bl_taskset_lolbo/bin/python -m unittest test_generation.GenerationTests.test_taskset_cap200_unique_random_fill_and_journal_resume
```

Run `python -m unittest discover -s plots -p test_audit_semanticopt_proposals.py`
from this repository, and `python -m unittest test_recovery` from the new
SemanticOPT campaign's `operations/` using `bolt_clean_venv`. The completed-subset
[proposal audit](../plots/audits/semanticopt_base50_20261229.json) documents its
capture time and journal identities; it is not a full-cohort quality conclusion.

## Adaptive query FSBO on 2 December 2026

- Forty CPU checks passed across the new adaptive policy/backend/staging tests
  and the existing FSBO batch, query batch, retrieval representation and SQL
  resource recovery suites, using the installed `bolt_clean_venv` environment.
- The new checks cover uniqueness, canonical feature ranking without a second
  decode, radius bounds, partial outcome blocks, shrink/expand thresholds,
  cooldown, center changes, interrupted SQL batch recovery, code/settings pins,
  and fresh paused staging with checkpoint verification.
- The snapshot verifier passed all 32,784 source hashes, ten required entry
  points and fourteen environment exports after the opt-in source amendment.
- No live GPU decoder/model integration or SQL optimization pilot was launched.
  CPU checks use fake inference/measurements and real native plan fixtures;
  they do not establish improved convergence or throughput.

See [QUERY_ADAPTIVE_FSBO.md](QUERY_ADAPTIVE_FSBO.md) for policy settings and the
separate training-query integration/staging procedure.

## Evening refresh on 28 November 2026

- All 32,730 captured source hashes and ten required entry points passed the
  snapshot verifier, with fourteen Python environment exports and PostgreSQL
  specifications present.
- The snapshot includes the additional isolated PostgreSQL provisioning,
  admission and supervision code for 44 total BOLT workers and 24 VAE services,
  plus the queued query RGPE implementation. Historical status JSON files
  describe their capture time; they are not live deployment instructions.
- Nineteen operational placement and fallback checks passed in the deployed
  `bolt_clean_venv` environment. All fourteen added SQL workers saved new
  measurements; resource samples and verification evidence are preserved in
  the campaign's `scale_20261128` directory.
- All 29 final-model bundles are prepared, totaling 420,374,215,279 bytes.
  Direct HTTPS to `huggingface.co` failed from all four campaign servers.
  After the user authorized HF Mirror, authentication as `shansoround`, private
  repository creation and verified model uploads succeeded through that endpoint.
  Publication is in progress; completed model revisions are recorded in
  `/root/data/discreteDomains-final-models/hf-publication.json`.

The uploader checks authentication before hashing large payloads. The persistent
publisher writes live progress and per-bundle logs; the dataset's completion
receipt is separate. See [MODELS.md](MODELS.md) and
[RESULTS_PUBLICATION.md](RESULTS_PUBLICATION.md).

Six CPU migration tests passed after the publication update: the original model
round-trip/conflict checks, preservation of original model cards with valid Hub
metadata, live WAL backup/discovery, and result archive extraction excluding
intermediate checkpoints. The full GitHub source scan completed with zero
credential findings. Published GitHub commit `bb77e375dd8883b2c26b6acf5f90d2bf043c0eee`
was verified against the reviewed local tree through the GitHub API.

## Refresh on 28 November 2026

- All 32,596 source/configuration/workload hashes matched the refreshed inventory,
  including ten required entry points. Fourteen Python environment exports and
  the PostgreSQL specification were present. Baseline coverage checks passed.
- Peptide initialization validation passed for 120,000 stored entries: 100 unique
  feasible sequences per task, the 800/200 split, hashes and pool alignment.
- Gitleaks scanned 219.4 MB of the refreshed repository and reported zero findings.
- Three CPU migration tests passed: RGPE payload/metadata round trip, corrupted
  payload detection, preview without writes, destination-conflict rejection and
  path-traversal rejection. No Hugging Face credentials or network were used.
- Selected ordinary model files were SHA256-hashed on this host. Source-row
  digests for RGPE are checked against actual bytes as each task is exported.
- Thirty completed peptide online checkpoints were exported to final model
  parameters on CPU. Every exported parameter tensor/scalar matched its original
  checkpoint after reload. Histories, RNG and trust-region resume state were
  excluded from those exports and remain separate scientific-state artifacts.
- The new migration Python files compiled and the publication shell helper
  passed syntax validation. No production experiment files were modified.

At that earlier capture, Hugging Face publication had not been performed.
RGPE export progress is recorded on shared storage; only a
completed bundle has `payload-manifest.json`. A full upload checks every expected
catalog bundle before starting and writes receipts only after remote verification.
No clean-server experiment or hardware integration has been validated by these
packaging checks.

## Original validation on 21 November 2026

The following checks ran against the migration copy on the original server:

- All 31,229 captured source/configuration/workload file SHA256 hashes matched
  the inventory; ten required domain/native/baseline entry points were present.
- Nine Python environment metadata exports succeeded, including the Python 3.7
  RGPE environment. PostgreSQL 16.15 Conda package specifications were exported
  separately.
- Seventeen peptide CPU tests passed: target/source rollback behavior, exact
  parameter/buffer restoration, RNG/probe isolation, numerical failure handling,
  and the 20-round/two-attempt scheduling policy.
- Thirteen query CPU tests passed: separate retrieval encoder/cache, FSBO batch
  behavior, batch selection, novelty and measurement accounting.
- Sixty-one Python migration/current-campaign files parsed successfully, and
  all migration shell scripts passed `bash -n`.
- A full source-layout restore into a fresh `/tmp` directory succeeded without
  conflicts. The restore helper also supports preview and refuses overwrites.
- A fixture SQLite journal was backed up with its measured rows preserved and
  `quick_check` passing; conflicting restore files were correctly rejected.
- A local rsync fixture preserved the artifact directory layout and excluded
  source files already captured by Git. All 25 primary configured absolute
  input/model paths existed on the capture host.
- Gitleaks 8.30.1 reported zero findings after removing embedded API credentials
  from eight copied shared-helper files. `.gitleaks.toml` permits SHA256 file
  identities and the literal generated-event path format used by journals.

The domain tests used the existing server's installed environments and native
dependencies. They made no oracle calls and launched no training or evaluation
campaign. These results do not establish that a clean machine has all model
weights, database data, system libraries or sufficient hardware.

No environment archive was built, artifact transfer was performed, new-server
GPU/SQL integration test was run, or complete experiment was rerun. The pack,
transfer and restore tools make those follow-up steps explicit. Source exports
are a point-in-time copy; active campaigns can continue changing their live
status/results after this capture.
