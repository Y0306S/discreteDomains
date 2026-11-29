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

The 29 November deployment uses 12 model file workers and 8 archive workers on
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

LLMOptimizer5's existing RGPE uploader remains on the earlier native backend
trial, retaining its hashing and upload work. Its isolated source copy must be
updated explicitly before changing that deployment. Xet remains disabled, and
the endpoint remains `https://hf-mirror.com` on both servers.

Higher concurrency is a tunable setting, not a guaranteed speedup. Measure
combined sustained throughput and retry rates before revising an ETA. Active
transfer buffers and protocol retries are not remotely verified uploaded bytes.
