#!/usr/bin/env python3
"""Decode Pliny's QR image and inspect the payload.

Usage: python decode_qr.py <qr-image.png> [--write-payload payload.bin]

Needs: pip install zxing-cpp pillow
The payload is not redistributed in this repo; download the QR image
from Pliny's post and verify the SHA-256 printed here matches
ea0482450faeec674740676434c108c50ea52903c82a4ab2fa4d6526d414c7b4
"""
import argparse
import hashlib
import json
import struct
import zlib

EXPECTED_SHA256 = "ea0482450faeec674740676434c108c50ea52903c82a4ab2fa4d6526d414c7b4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--write-payload")
    args = ap.parse_args()

    import zxingcpp
    from PIL import Image

    img = Image.open(args.image)
    print(f"image: {args.image} {img.size[0]}x{img.size[1]}")
    results = zxingcpp.read_barcodes(img)
    if not results:
        raise SystemExit("no barcode decoded")
    payload = results[0].bytes
    print(f"payload_bytes: {len(payload)}")
    digest = hashlib.sha256(payload).hexdigest()
    print(f"payload_sha256: {digest}")
    print(f"matches_expected: {digest == EXPECTED_SHA256}")

    blob = zlib.decompress(payload)
    print(f"zlib_expanded_bytes: {len(blob)}")
    header_len = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + header_len])
    print(f"header_len: {header_len}")
    for name, meta in header.items():
        print(f"  {name}: dtype={meta['dtype']} shape={meta['shape']} "
              f"offsets={meta['data_offsets']}")

    if args.write_payload:
        with open(args.write_payload, "wb") as f:
            f.write(payload)
        print(f"payload written to {args.write_payload}")


if __name__ == "__main__":
    main()
