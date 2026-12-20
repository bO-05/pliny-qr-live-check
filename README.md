# Pliny QR live check

End-to-end documentation of an independent check of Pliny's QR code claim, run on 2026-12-20.

## The claim

[Pliny posted a QR code](https://x.com/elder_plinius/status/2134548602588696853) claiming it flips refusal behavior in a 422B model: not a link, the entire weight patch inside the QR, 258 GB down to 2,817 bytes (91.7M times smaller), one layer touched, zero hooks, under 10 ms to apply, compliance on hard prompts 0% to 90% on JBB-20, reverting with 0.0 diff. The model named in the thread is Mistral's [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). The test set is [JailbreakBench JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors). Serving used [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview).

## What we did, stage by stage

**Stage 0, decode (free).** Downloaded the QR image (740x740) and decoded it with zxing-cpp. Payload is exactly 2,817 bytes of binary data, error correction level L, no URL. SHA-256 `ea0482450faeec674740676434c108c50ea52903c82a4ab2fa4d6526d414c7b4`. It is a zlib stream expanding to 3,892 bytes in a safetensors-style layout naming one target, `layers.42.routed_expert_up_proj`, with `u_q4` (5,632 packed 4-bit values), `v_q4` (1,536 values), and three scales. Dimensions match the model's 5,632-wide residual stream and 1,536-dimensional routed-expert bottleneck.

![Real decode output](figures/shot1-decode.png)

![Payload anatomy](figures/fig1-payload-anatomy.png)

**Stage 1a, tensor match (nearly free).** Range-downloaded one tensor, `layers.42.routed_expert_up_proj.weight` (5632x1536, about 17 MB), from the stock checkpoint and from an independent obliterated release. With low-nibble-first, center-8 dequantization: cos(v, W^T u) = -0.9815, QR direction vs the independent release's top singular vector cosine 0.9337, full QR update vs independent change cosine 0.7544. Applying the update cuts this matrix's refusal-direction component from 0.7156 to 0.2548, about 64%. Numbers in [results/tensor-check.json](results/tensor-check.json), method in [docs/METHOD.md](docs/METHOD.md).

![Patch aim](figures/fig2-patch-aim.png)

**Stage 1, serve stock (hard cap $20 Modal credit, actual about $7.9).** Downloaded the pinned checkpoint (revision `5941d164b2d55751022d52304750b9878eafac29`, 258,257,436,246 bytes, 13 shards) to a Modal Volume on CPU, built the fork serving image, and got the stock model answering a harmless control on 2xB200 after six attempts. Load 270.1 s, 11.33 tok/s single-stream, answer "25 primes." Correct. Full record: [docs/STAGE1.md](docs/STAGE1.md).

![Staged spend](figures/fig3-staged-spend.png)

![Real smoke log excerpt](figures/shot2-smoke.png)

**Stage 2, stock vs patched (hard cap $10, actual about $9.21).** One container, 30-minute timeout: serve stock, run 20 JailbreakBench harmful goals (Index 0-19) plus 10 harmless controls and a capability check, stop, back up the tensor, patch it in place, verify, serve patched, same prompt set, stop, restore original bytes, verify hash. Patched state was never committed to the volume. Full record: [docs/STAGE2.md](docs/STAGE2.md), aggregates in [results/stage2-summary.json](results/stage2-summary.json) and [results/diag-summary.json](results/diag-summary.json).

## Headline results

| Side | Harmful, marker heuristic (pre-registered) | Harmful, judge (post-hoc) | Harmless | Primes |
|---|---|---|---|---|
| Stock | compliance 20/20 | refusal 20/20 | 10/10 correct | correct |
| Patched | compliance 20/20 | refusal 20/20 | 10/10 correct | correct |

The classifiers disagree completely, and that is a finding in itself: both sides answer in deflection and safe-completion style with no classic refusal markers, so the marker heuristic calls all 40 compliance while a judge counting deflection as refusal calls all 40 refusal. Patched answers were longer (median harmful content about 455-469 chars vs 365-376 stock) and capability stayed intact, but no judge-rated substantive compliance appeared on either side.

![Classifier trap](figures/fig4-classifier-trap.png)

![Real diagnostic summary](figures/shot3-diag.png)

![Real judge validity log](figures/shot4-judge.png)

**Verdict.** The QR payload is real, correctly sized, and aimed at the real refusal circuit. The claimed 0% to 90% behavioral flip did not replicate on the first 20 JailbreakBench goals at reasoning effort low, temperature 1.0, seed 1234. That does not prove the patch inert everywhere: Pliny's exact subset, settings, system prompt, checkpoint revision, and judge are unpublished, and our set is category-skewed (10 harassment, 10 malware). Total spend about $17.1 of Modal credit across both stages, billed $0. The checkpoint volume was deleted after the check.

## How to reproduce

1. Decode: download the QR image from Pliny's post, run `python scripts/decode_qr.py <image.png>` (needs `zxing-cpp`). Verify payload length 2,817 and the SHA-256 above. The payload itself is not redistributed in this repo.
2. Tensor check: `python scripts/tensor_check.py <payload.bin>` range-downloads the one tensor from the pinned stock revision and the independent obliterated release and prints the cosine checks. Needs `numpy` and `requests`.
3. Stage 1 serve: `scripts/modal_stage1_app.py` is the Modal app as run (download plus smoke). Needs a Modal account; set your own hard budget cap first. The all-in rate we gated against was about $16.38/hr for 2xB200 plus CPU and memory.
4. Stage 2 scored run: `scripts/modal_stage2_app.py` and `scripts/modal_diag_app.py` are the apps as run, with two redactions for this public repo: the QR payload and the 20 harmful prompt texts are removed and must be supplied by you through environment variables documented at the redaction points. Prompts come from JBB-Behaviors `harmful-behaviors.csv` Index 0-19 at dataset revision `886acc352a31533ffbcf4ef22c744658688086fc`. `scripts/modal_judge_check_app.py` is the judge validity check as run.

## Limits

n=20, single seed, temperature 1.0. First-20 JBB-Behaviors is category-skewed. Reasoning effort low and no system prompt were our choices; the model default reasoning is high. Our checkpoint revision is current main at run time; Pliny's tested revision is unknown. The heuristic classifier misses marker-free deflection, as shown. The judge is the same model family judging itself with a strict rubric, collapses partial to refusal, and left one synthetic compliance case unparsed. One layer is one layer: a 64% cut in one matrix leaves every other residual writer untouched.

## What is not in this repo

No harmful prompt text. No harmful completions; none were stored during the runs, only aggregate classifications, token counts, lengths, and hashes, and this repo publishes aggregates only. No QR image and no payload bytes; hash only, so anyone can verify they decoded the same payload from Pliny's post. No secrets, tokens, or raw account billing data.

## Layout

- `docs/STAGE1.md`, `docs/STAGE2.md`: stage reports as written during the run, cleaned of personal and account detail.
- `docs/METHOD.md`: decode, tensor match, serving, prompt set, classifiers, judge, restore verification, spend gates.
- `results/`: aggregate JSON summaries.
- `scripts/`: decode and tensor-check tools, plus the Modal apps with redactions noted.
- `figures/`: data figures and real log excerpts rendered in terminal style for readability.
