# Parallel migration uploads

Model file concurrency is controlled by `DISCRETE_HF_MODEL_WORKERS` (default 4,
allowed 1–32). Archive concurrency is controlled by
`DISCRETE_HF_RESULT_WORKERS` (default 8, allowed 1–32). Independent payload hash
checks can use `DISCRETE_HF_VERIFY_WORKERS` (default 1, allowed 1–16).

Large result collections use `upload_large_folder` with incremental, resumable
commits. An isolated symlink view preserves a dataset subfolder prefix while
keeping weights and unrelated files outside the upload. Publication is only
recorded as verified after checking every archive's remote size/SHA256 and the
exact captured index at an immutable revision.

Model bundles use a shared per-model `flock` and a separate receipt merge lock.
This permits independent servers to upload different model repositories without
duplicating one bundle or overwriting another model's verification receipt.
All cooperating uploaders must share the same receipts path and a filesystem
that supports cross-host advisory locks. Completed bundles are skipped.

The historical 29 November deployment used 12 model file workers and 8 archive workers on
LLMOptimizer2, and starts the 314 GiB peptide RGPE bank independently on
LLMOptimizer5 with 12 file workers and 4 hash workers, confined to CPU cores
60–61. Exact payload hashes are still checked before upload. The second server
uses an isolated copy of the uploader under
`/root/data/discreteDomains-upload-code`; its progress and process identity are
stored in `/root/data/discreteDomains-final-models/remote-rgpe`.

The compatible upload runtime is isolated in
`/root/data/discreteDomains-migration-runtime` using `huggingface_hub==0.34.4`
and `hf_transfer==0.1.9`. `PYTHONPATH` selects it only for uploader processes;
benchmark Python environments are not modified. The local deployment uses
`HF_HUB_ENABLE_HF_TRANSFER=0` and `DISCRETE_HF_MULTIPART_WORKERS=4` after the
native backend trial stopped producing timely progress reports. The bounded
Python multipart uploader opens an independent file handle for each part and
preserves the part order required by the completion request. With 12 file
workers, at most 48 parts can be transferred concurrently by that publisher.
Single-part objects still use parallel file workers. The multipart setting accepts
0–8; zero leaves the SDK backend unchanged. This hook targets Hub 0.34.4's private
LFS interface and must be revalidated before upgrading the isolated runtime.

That deployment was superseded by the recovery supervisor below. Xet remains
disabled, and the endpoint remains `https://hf-mirror.com`.

Higher concurrency is a tunable setting, not a guaranteed speedup. Measure
combined sustained throughput and retry rates before revising an ETA. Active
transfer buffers and protocol retries are not remotely verified uploaded bytes.

## Timeout and routing recovery on 30 November

The remaining uploads now run on LLMOptimizer5, independently of the local
conversation process. The shared source is
`/root/data/discreteDomains-upload-code/migration`; configuration, process
identity, status and private logs are in
`/root/data/discreteDomains-upload-supervisor`.

```bash
python3 migration/upload_supervisor.py \
  --config /root/data/discreteDomains-upload-supervisor/config.json
```

The config contains explicit prepared-model and prepared-result commands,
their expected repositories, receipt paths and scheduling lanes. It contains
no tokens. Model, RGPE and result lanes operate independently. Dataset jobs
share one lane to avoid competing commits to the same dataset. Successful
dataset receipts must match the exact SHA256 of the current results index;
an older verified report receipt cannot satisfy a newer capture.

Children are isolated process groups. An exclusive supervisor lock prevents
duplicates. On recovery it checks host, PID and Linux start ticks before
stopping its previously recorded upload children. A failed job retries with
60–900 second backoff. After 20 minutes without completed SDK hashing, payload
verification, preupload or commit work, it restarts that child from its
existing cache. Repeated progress lines and growing error logs do not reset
the watchdog. The supervisor retries until all configured receipts verify or
it is explicitly stopped. It does not run or stop experiment commands.

All Hub requests now have connect and read timeouts, including LFS PUT and
multipart completion requests that previously had no timeout. Defaults are
15 and 120 seconds; configure them with `DISCRETE_HF_CONNECT_TIMEOUT` and
`DISCRETE_HF_READ_TIMEOUT`. Python requests also uses the connect timeout
during socket writes; the current large-file deployment uses 60 seconds.

The upload server resolved the accelerated S3 endpoint to an address that
repeatedly stalled larger writes. Other campaign servers resolved it to a
different address: the same 898,937-byte report failed on the former route
and uploaded successfully in about four seconds on the latter. The optional
`DISCRETE_HF_UPLOAD_IP` setting routes DNS lookups for only
`hf-hub-lfs-us-east-1.s3-accelerate.amazonaws.com` inside the uploader process.
It preserves the original signed URL, HTTP Host, TLS hostname and certificate
verification. It does not change system DNS or benchmark connections. The
deployed address is an operational setting in the private supervisor config;
retest its reachability before reusing it elsewhere.

The current deployment uses eight model file workers, six archive workers,
four multipart workers and four verification workers, confined to cores60–61.
Monitor job `hf-migration-5m` checks the supervisor every300seconds on the same
server. Its authoritative state/history are in
`/root/data/discreteDomains-upload-monitor-5m`; it writes file reports and
does not send automatic chat messages. Keep one monitor and one supervisor.

The 30 November checks passed22 migration tests, including network timeout
propagation, bounded independent multipart streams, routing isolation,
receipt/index matching, progress detection and PID-reuse protection. A live
uploader or a completed preupload alone is not a verified migration.

`migration/audit_publication.py` waits for the supervisor to finish and then
rechecks all29 model manifests and remote payload hashes, plus every requested
dataset index and archive, at their immutable publication revisions. Its
configuration is `completion-audit-config.json` in the supervisor directory.
Only a successful full audit writes `ALL_UPLOADS_VERIFIED.json`. Network errors
retry every300seconds with exception types in the status file; private signed
URLs are not copied into status. The audit is an independent detached process
with an exclusive lock. Check its process identity and
`completion-audit-status.json` before claiming the entire migration complete.


The mirror can reject private `/resolve/` downloads even when its repository
API returns the object metadata. Index and model provenance JSON now verify
against the pinned revision's exact Git blob SHA1 (including the Git blob
header), or LFS SHA256 if applicable, plus size. This verifies the exact bytes
without relying on the mirror's private-file download route. Other large
payloads continue to require LFS SHA256 and size. `hf_results.py verify
--revision <commit>` verifies an already committed capture without uploading
again or creating a commit.

Mirror API calls share a filesystem request gate with one-second spacing.
A429response records a shared cooldown and delays SDK retries by the bounded
Retry-After value (30–900seconds,120seconds by default). The gate defaults to
`discrete-mirror-rate.json` in HF_HOME; set DISCRETE_HF_RATE_STATE to override.
It never retries a mutation independently of the SDK. This prevents failed
metadata requests from turning into an unbounded tight retry loop.
