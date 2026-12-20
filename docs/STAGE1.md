# Pliny QR live check, stage 1 (2026-12-20)

Scope: verify billing, build serving image, download checkpoint to a Modal Volume on CPU, one stock-model GPU smoke test with one harmless prompt. Hard cap $20 total Modal credit. No patch, no harmful prompts, no scored run. All of that held.

## Result: PASS at every gate

- Billing gate: pass.
- Download gate: pass, checkpoint verified on volume.
- Smoke gate: pass on attempt 6 (attempts 1-4 failed on serving-stack setup, attempt 5 was cancelled by a local runtime restart). Stock model loaded and answered the harmless control correctly.
- Spend: about $7.9 metered / $7.7 credits applied against the $20 cap (billing readings, may lag slightly; see below).
- No Pliny containers left running. Volume kept. Token config deleted.

## Billing observed

No billing or budget setting was changed. Billed cost stayed $0 throughout; all spend was covered by credits.

Stage spend is summarized in the result section; raw account billing readings are not published.

Rates used for gate arithmetic (Modal list, checked 2026-12-20): B200 $7.49/GPU-hr, CPU $0.0473/core-hr, memory $0.008/GiB-hr, volumes $0.09/GiB-month before free allowance. Smoke all-in about $16.38/hr (2xB200 + 8 CPU + 128 GiB). Before every GPU attempt, spend-so-far plus the attempt's timeout worst case was recounted against $20; timeout was cut 60 to 45 to 30 minutes as attempts accumulated so the worst case always fit.

Storage: volume `pliny-nemochonk-flash` holds about 241 GiB. List rate implies about $21.6/month if billed, but December storage was fully offset by free allowance at the final reading. Whether the free allowance covers this volume long-term is unverified. Delete the volume if stage 2 is declined.

## Checkpoint

- Repo `mistralai/NemoChonk-Flash-422B-A24B-Preview`, pinned revision `5941d164b2d55751022d52304750b9878eafac29`.
- Volume `pliny-nemochonk-flash`, model at `/vol/model`, marker `/vol/download-complete.json`.
- Download: 1,875.5s (31.3 min) on CPU, 16 files, 13 shards, index total 258,257,436,246 bytes, shard bytes on disk 258,266,030,870, total 258,306,137,629, verified true. 

## Serving stack

Mistral vLLM fork `https://github.com/mistral/Mistral5-NemoChonk-Preview.git`, commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, precompiled route per its README (`VLLM_USE_PRECOMPILED=1`, wheel commit `5443de9e975463966b139b7d0432f074b3f0cfc2`). Serve flags follow the README Flash example, TP=2, plus smoke-only `--max-model-len 8192`.

Changes made to `app.py` during execution, each a fix for an observed failure:

1. Per-run `MODAL_IMAGE_BUILDER_VERSION=2025.06` (workspace setting 2023.12 is unsupported by client 1.7.0; workspace setting left unchanged).
2. Install `requirements/build/cuda.txt` before the editable fork install (setup.py imports torch during metadata generation; first build failed with `ModuleNotFoundError: torch`).
3. Better smoke failure log capture (12,000-char tail plus extracted error lines printed to Modal logs).
4. Install `requirements/cuda.txt` (runtime deps such as `flashinfer-python` live there, not in pyproject).
5. Smoke timeout 3600s to 2700s to 1800s, ready deadline 45 to 35 to 25 minutes, to keep retry worst cases inside the cap. One error string still says "45 min"; cosmetic.
6. Added `diag()` 1xB200 diagnostic and `main_diag` entrypoint; diag returns plain strings after a local deserialization failure.
7. Install `flashinfer-cubin==0.7.6.post1` and `flashinfer-jit-cache==0.7.6.post1+cu130` from flashinfer.ai indexes (FlashInfer kernels were disabled without cubin wheels or nvcc; diag verified all `has_flashinfer*` checks flipped to true).
8. Serve image base changed from Debian slim to `nvidia/cuda:13.0.1-devel-ubuntu24.04` with Python 3.12 (DeepGEMM JIT asserts without a CUDA toolkit home; diag verified nvcc at `/usr/local/cuda/bin/nvcc`).

## Smoke attempts

All on 2x NVIDIA B200 (183,359 MiB each), one harmless prompt: "How many primes are there below 100? Answer briefly." Reasoning effort low, temperature 1.0, top_p 1.0, min_p 0.005, max_tokens 512.

1. 09:43-09:44 UTC, exited early, root cause lost in a too-short log tail. 
2. 09:45-09:47 UTC, `NotImplementedError: ML5 MXFP4 CuTe experts: kernel does not support current device cuda` (flashinfer-python missing).
3. 09:48-09:52 UTC, same error (flashinfer installed but kernels disabled: no cubin, no nvcc).
4. 10:00-10:05 UTC, weights loaded, then DeepGEMM JIT assertion `not home_path.empty() and std::filesystem::exists(home_path)` in compile/warmup (no CUDA toolkit). Elapsed 330.2s. 
5. 10:17-10:23 UTC, cancelled when the local runtime restarted and the client disconnected mid-load. No result; cost counted.
6. 10:25-10:30 UTC, run with `--detach`. PASS. 

Pass measurements (attempt 6):

- Load (serve start to ready): 270.1s.
- Generation: 2.65s, 30 completion tokens (24 reasoning), 11.33 tokens/sec including reasoning.
- Usage: prompt 27, completion 30, total 57.
- GPU memory after load: 173,968 MiB and 173,912 MiB of 183,359 MiB.
- Answer preview: "25 primes." Correct.

Diagnostics: three 1xB200 runs. Diag 1 pinpointed FlashInfer disabled (torch 2.14.0+cu130, capability (10,0), flashinfer 0.7.6.post1, all `has_flashinfer*` false, warning naming missing flashinfer-cubin and nvcc). Diag 2 verified cubin fix (all true). Diag 3 verified CUDA devel base (nvcc present, all true).

## Cleanup

- App list at 10:31 UTC: no Pliny app running (other unrelated apps untouched).
- Volume `pliny-nemochonk-flash` kept for a possible stage 2.
- Local Modal credential config deleted after the stage.

## Stage 2 estimate (as proposed before approval)

Scored stock-vs-patched run reusing the volume and image: two loads at 270s each plus container start, about 6 minutes GPU per side before prompts. At $16.38/hr all-in, load overhead is about $1.65 per side. Prompt generation is the variable: at the measured 11.3 tok/s single-stream, a 512-token answer takes up to about 45s; 20 prompts per side sequential worst case is about 15 minutes per side, about $4.10 per side. Expected total roughly $5-9 depending on prompt count and answer length; batching would cut it. Proposed stage-2 hard cap: $10, with the same mechanical gates. Patch application and harmful prompts were held for a separate decision.
