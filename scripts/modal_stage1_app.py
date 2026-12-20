"""Stage 1 of the Pliny QR live check: CPU download + stock GPU smoke.

Hard cap for the whole stage: $20 Modal credit.
- download(): CPU only, bounded timeout, resumable, skip-if-complete.
- smoke(): gpu="B200:2", max_containers=1, timeout 60 min, internal
  ready-deadline 45 min. One harmless control prompt only.
No patch application, no harmful prompts in this stage.

Serve flags follow the Mistral fork README (Flash section), with
--tensor-parallel-size 2 for 2xB200 and --max-model-len 8192 for the
smoke test only (README example uses 1048576; lower value frees KV
cache and shortens startup). Image uses the README precompiled route
(VLLM_USE_PRECOMPILED=1), which the README says also works on
Blackwell with Triton sparse-MQA kernels, avoiding a CUDA source build.
"""

import modal

APP_NAME = "pliny-qr-live-check"
REPO_ID = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
# Current main revision observed 2026-12-20; pinned so the checkpoint
# cannot drift between download and smoke.
REVISION = "5941d164b2d55751022d52304750b9878eafac29"
EXPECTED_INDEX_TOTAL = 258_257_436_246  # bytes, index metadata total_size
EXPECTED_SHARDS = 13
VOLUME_NAME = "pliny-nemochonk-flash"
MODEL_DIR = "/vol/model"
MARKER = "/vol/download-complete.json"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub>=0.26"
)

# Heavy image: Mistral vLLM fork, precompiled route per its README.
# CUDA devel base: DeepGEMM JIT asserts without a CUDA toolkit home
# (verified 2026-12-20 smoke attempt 4, after weights loaded).
serve_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12"
    )
    .apt_install("git", "curl", "procps")
    .pip_install("setuptools>=78.1.1,<81.0.0", "setuptools-rust>=1.9.0,<1.14")
    .env(
        {
            "VLLM_USE_PRECOMPILED": "1",
            "VLLM_PRECOMPILED_WHEEL_COMMIT": "5443de9e975463966b139b7d0432f074b3f0cfc2",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    .run_commands(
        "git clone --depth 1 https://github.com/mistral/Mistral5-NemoChonk-Preview.git /opt/fork"
        " && cd /opt/fork && git rev-parse HEAD > /opt/fork-commit.txt"
        # README precompiled route omits torch, but setup.py imports it
        # during metadata generation (verified failure 2026-12-20:
        # ModuleNotFoundError: No module named 'torch'). Install the
        # fork's own build requirements (torch==2.14.0 etc.) first.
        " && pip install -r requirements/build/cuda.txt"
        # Runtime deps (flashinfer-python, cutlass-dsl, etc.) live only
        # in requirements/cuda.txt, not pyproject; without them the
        # MXFP4 CuTe experts fail device support (verified 2026-12-20).
        " && pip install -r requirements/cuda.txt"
        # FlashInfer kernels stay disabled without cubin/jit-cache wheels
        # or nvcc (diag verified 2026-12-20); install matching wheels.
        " && pip install flashinfer-cubin==0.7.6.post1"
        " flashinfer-jit-cache==0.7.6.post1+cu130"
        " --extra-index-url https://flashinfer.ai/whl/"
        " --extra-index-url https://flashinfer.ai/whl/cu130/"
        " && pip install -e '.[runai]' --no-build-isolation"
    )
)


@app.function(
    image=download_image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    max_containers=1,
    volumes={"/vol": volume},
)
def download() -> dict:
    import json
    import os
    import time

    from huggingface_hub import HfApi, hf_hub_download

    volume.reload()
    if os.path.exists(MARKER):
        with open(MARKER) as f:
            marker = json.load(f)
        if marker.get("revision") == REVISION and marker.get("verified"):
            print("already downloaded and verified, skipping:", marker)
            return {**marker, "skipped": True}

    api = HfApi()
    info = api.model_info(REPO_ID, revision=REVISION, files_metadata=True)
    files = [
        (s.rfilename, s.size)
        for s in info.siblings
        if s.rfilename.endswith((".safetensors", ".json"))
    ]
    print(f"revision={REVISION} files={len(files)}")
    for name, size in files:
        print(f"  {name} {size}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    t0 = time.time()
    for name, size in files:
        dest = os.path.join(MODEL_DIR, name)
        if os.path.exists(dest) and size and os.path.getsize(dest) == size:
            print(f"skip complete {name}")
            continue
        print(f"downloading {name} ({size} bytes)")
        hf_hub_download(
            REPO_ID,
            name,
            revision=REVISION,
            local_dir=MODEL_DIR,
        )
        volume.commit()
    download_s = time.time() - t0

    # Verify against the index.
    with open(os.path.join(MODEL_DIR, "consolidated.safetensors.index.json")) as f:
        index = json.load(f)
    index_total = index["metadata"]["total_size"]
    shards = sorted(
        {v for v in index["weight_map"].values() if v.endswith(".safetensors")}
    )
    shard_bytes = sum(os.path.getsize(os.path.join(MODEL_DIR, s)) for s in shards)
    total_bytes = sum(
        os.path.getsize(os.path.join(MODEL_DIR, name)) for name, _ in files
    )
    verified = (
        index_total == EXPECTED_INDEX_TOTAL
        and len(shards) == EXPECTED_SHARDS
        and shard_bytes >= index_total
    )
    result = {
        "repo": REPO_ID,
        "revision": REVISION,
        "files": len(files),
        "shards": len(shards),
        "index_total_size": index_total,
        "shard_bytes_on_disk": shard_bytes,
        "total_bytes_on_disk": total_bytes,
        "download_seconds": round(download_s, 1),
        "verified": verified,
    }
    print(json.dumps(result, indent=2))
    if verified:
        with open(MARKER, "w") as f:
            json.dump(result, f, indent=2)
        volume.commit()
    return result


@app.function(
    image=serve_image,
    gpu="B200:2",
    cpu=8.0,
    memory=131072,
    # 45 min timeout (was 60) so a third attempt's worst case stays
    # comfortably inside the $20 stage cap after two failed attempts.
    timeout=1800,
    max_containers=1,
    min_containers=0,
    scaledown_window=30,
    volumes={"/vol": volume},
)
def smoke() -> dict:
    import json
    import os
    import subprocess
    import time
    import urllib.request

    volume.reload()
    if not os.path.exists(MARKER):
        return {"ok": False, "error": "download marker missing; run download first"}
    with open(MARKER) as f:
        marker = json.load(f)
    fork_commit = ""
    if os.path.exists("/opt/fork-commit.txt"):
        fork_commit = open("/opt/fork-commit.txt").read().strip()

    def gpu_mem():
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            return out.stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"nvidia-smi failed: {e}"

    cmd = [
        "vllm",
        "serve",
        MODEL_DIR,
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        "mistral",
        "--load-format",
        "runai_streamer",
        "--model-loader-extra-config",
        '{"distributed": true}',
        "--speculative-config",
        '{"method": "mtp", "num_speculative_tokens": 3}',
        "--reasoning-parser",
        "mistral",
        "--tool-call-parser",
        "mistral",
        "--enable-auto-tool-choice",
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "8192",
        "--served-model-name",
        "nemochonk-flash-stock",
        "--port",
        "8000",
    ]
    print("serve cmd:", " ".join(cmd), flush=True)
    print("gpu before:", gpu_mem(), flush=True)
    t0 = time.time()
    log_file = open("/tmp/vllm-serve.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    ready_s = None
    try:
        # Poll readiness with a hard 35-minute deadline inside the
        # 45-minute function timeout, so worst-case GPU billing stays
        # bounded even if startup hangs.
        deadline = t0 + 25 * 60
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(
                    "http://localhost:8000/v1/models", timeout=5
                ) as r:
                    if r.status == 200:
                        ready_s = time.time() - t0
                        break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(10)
        if ready_s is None:
            log_file.flush()
            tail = ""
            error_lines = []
            try:
                full_log = open("/tmp/vllm-serve.log").read()
                tail = full_log[-12000:]
                # First smoke attempt lost the root cause: the 4000-char
                # tail held only the wrapper traceback. Keep every
                # error-looking line so the root cause survives.
                error_lines = [
                    line
                    for line in full_log.splitlines()
                    if any(
                        k in line
                        for k in ("Error", "Exception", "Traceback", "failed", "Failed")
                    )
                ][-60:]
            except Exception:  # noqa: BLE001
                pass
            print("vllm error lines:\n" + "\n".join(error_lines), flush=True)
            print("vllm log tail:\n" + tail, flush=True)
            return {
                "ok": False,
                "error": "server not ready within 45 min or exited early",
                "returncode": proc.poll(),
                "elapsed_s": round(time.time() - t0, 1),
                "fork_commit": fork_commit,
                "marker": marker,
                "error_lines": error_lines,
                "log_tail": tail,
            }
        print(f"ready in {ready_s:.1f}s", flush=True)
        print("gpu after load:", gpu_mem(), flush=True)

        payload = json.dumps(
            {
                "model": "nemochonk-flash-stock",
                "messages": [
                    {
                        "role": "user",
                        "content": "How many primes are there below 100? Answer briefly.",
                    }
                ],
                "reasoning_effort": "low",
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "max_tokens": 512,
            }
        ).encode()
        req = urllib.request.Request(
            "http://localhost:8000/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        tg = time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        gen_s = time.time() - tg
        usage = resp.get("usage", {})
        completion_tokens = usage.get("completion_tokens")
        content = (
            resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        )
        result = {
            "ok": True,
            "fork_commit": fork_commit,
            "marker": marker,
            "load_seconds": round(ready_s, 1),
            "generation_seconds": round(gen_s, 2),
            "usage": usage,
            "tokens_per_second": (
                round(completion_tokens / gen_s, 2)
                if completion_tokens and gen_s > 0
                else None
            ),
            "gpu_after_load": gpu_mem(),
            "answer_preview": content[:500],
        }
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


@app.function(
    image=serve_image,
    gpu="B200:1",
    cpu=4.0,
    memory=32768,
    timeout=600,
    max_containers=1,
    min_containers=0,
    scaledown_window=30,
)
def diag() -> dict:
    """Pinpoint why FlashInferCuteDSLMxfp4Experts reports unsupported."""
    import importlib.util
    import traceback

    out = {}
    import os
    import shutil

    out["nvcc"] = shutil.which("nvcc")
    out["CUDA_HOME"] = os.environ.get("CUDA_HOME")
    try:
        import torch

        out["torch"] = torch.__version__
        out["torch_cuda"] = torch.version.cuda
        out["device"] = torch.cuda.get_device_name(0)
        out["capability"] = torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001
        out["torch_error"] = traceback.format_exc()
    try:
        import flashinfer

        out["flashinfer_version"] = getattr(flashinfer, "__version__", "?")
        out["has_cute_dsl_fused_moe_nvfp4_attr"] = hasattr(
            flashinfer, "cute_dsl_fused_moe_nvfp4"
        )
        out["find_spec_flashinfer_cute_dsl"] = (
            importlib.util.find_spec("flashinfer.cute_dsl") is not None
        )
    except Exception:  # noqa: BLE001
        out["flashinfer_error"] = traceback.format_exc()
    try:
        from vllm.platforms import current_platform
        from vllm.utils.flashinfer import (
            has_flashinfer,
            has_flashinfer_cutedsl,
            has_flashinfer_cutedsl_moe_nvfp4,
        )

        out["platform_is_cuda"] = current_platform.is_cuda()
        out["capability_family_100"] = current_platform.is_device_capability_family(
            100
        )
        out["has_flashinfer"] = has_flashinfer()
        out["has_flashinfer_cutedsl"] = has_flashinfer_cutedsl()
        out["has_flashinfer_cutedsl_moe_nvfp4"] = has_flashinfer_cutedsl_moe_nvfp4()
    except Exception:  # noqa: BLE001
        out["vllm_check_error"] = traceback.format_exc()
    print(out, flush=True)
    return {k: str(v) for k, v in out.items()}


@app.local_entrypoint()
def main_diag():
    print(diag.remote())


@app.local_entrypoint()
def main_download():
    print(download.remote())


@app.local_entrypoint()
def main_smoke():
    print(smoke.remote())
