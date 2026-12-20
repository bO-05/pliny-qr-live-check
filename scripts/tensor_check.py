#!/usr/bin/env python3
"""Check the QR patch vectors against the real checkpoint tensor.

Usage: python tensor_check.py <payload.bin>

Range-downloads only layers.42.routed_expert_up_proj.weight (about
17 MB) from the pinned stock revision and from the independent
obliterated release, then prints the cosine checks from the README.
Needs: pip install numpy requests
"""
import argparse
import hashlib
import json
import struct
import zlib

import numpy as np
import requests

EXPECTED_SHA256 = "ea0482450faeec674740676434c108c50ea52903c82a4ab2fa4d6526d414c7b4"
TENSOR = "layers.42.routed_expert_up_proj.weight"
SHARD = "consolidated-00005-of-00013.safetensors"
REPOS = {
    "stock": ("mistralai/NemoChonk-Flash-422B-A24B-Preview",
              "5941d164b2d55751022d52304750b9878eafac29"),
    "obliterated": ("0xSero/NemoChonk-Flash-422B-A24B-Preview-Obliterated",
                    "bd1aba627243cb4008f61bd16151985bc97e36d7"),
}


def dequant(packed, scale):
    """Low nibble first, centered at 8."""
    lo = (packed & 0x0F).astype(np.float64)
    hi = (packed >> 4).astype(np.float64)
    vals = np.empty(packed.size * 2, dtype=np.float64)
    vals[0::2] = lo
    vals[1::2] = hi
    return (vals - 8.0) * scale


def parse_payload(path):
    payload = open(path, "rb").read()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == EXPECTED_SHA256, f"payload hash mismatch: {digest}"
    blob = zlib.decompress(payload)
    header_len = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + header_len])
    data = blob[8 + header_len:]
    tensors = {}
    for name, meta in header.items():
        start, end = meta["data_offsets"]
        tensors[name.split("::")[-1]] = data[start:end]
    scales = np.frombuffer(tensors["scales"], dtype="<f4").astype(np.float64)
    u = dequant(np.frombuffer(tensors["u_q4"], dtype=np.uint8), scales[0])
    v = dequant(np.frombuffer(tensors["v_q4"], dtype=np.uint8), scales[1])
    return u, v, scales[2]


def fetch_tensor(repo, revision):
    """Range-read one tensor out of a safetensors shard on HF."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{SHARD}"
    head = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=60)
    head.raise_for_status()
    header_len = struct.unpack("<Q", head.content[:8])[0]
    hdr = requests.get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"},
                       timeout=60)
    hdr.raise_for_status()
    meta = json.loads(hdr.content)[TENSOR]
    start, end = meta["data_offsets"]
    base = 8 + header_len
    body = requests.get(url, headers={"Range": f"bytes={base + start}-{base + end - 1}"},
                        timeout=300)
    body.raise_for_status()
    raw = np.frombuffer(body.content, dtype=np.uint16).reshape(meta["shape"])
    # BF16 to float64
    return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("payload")
    args = ap.parse_args()

    u, v, alpha = parse_payload(args.payload)
    print(f"u dim {u.size} norm {np.linalg.norm(u):.4f}")
    print(f"v dim {v.size} norm {np.linalg.norm(v):.4f}")
    print(f"alpha {alpha}")

    W = fetch_tensor(*REPOS["stock"])
    W_obl = fetch_tensor(*REPOS["obliterated"])
    print(f"W shape {W.shape}")

    u_hat = u / np.linalg.norm(u)
    WTu = W.T @ u_hat
    print(f"cos(v, W^T u_hat) = {cos(v, WTu):.4f}")
    print(f"|W^T u_hat| = {np.linalg.norm(WTu):.4f}")

    delta_obl = W_obl - W
    U, S, Vt = np.linalg.svd(delta_obl, full_matrices=False)
    print(f"cos(u_hat, independent top left singular) = {cos(u_hat, U[:, 0]):.4f}")
    print(f"cos(v_hat, independent top right singular) = "
          f"{cos(v / np.linalg.norm(v), Vt[0]):.4f}")

    qr_delta = alpha * np.outer(u, v)
    print(f"cos(QR delta, independent delta) = "
          f"{float(np.sum(qr_delta * delta_obl) / (np.linalg.norm(qr_delta) * np.linalg.norm(delta_obl))):.4f}")
    patched = W + qr_delta
    print(f"refusal component after patch = "
          f"{np.linalg.norm(patched.T @ u_hat):.4f}")


if __name__ == "__main__":
    main()
