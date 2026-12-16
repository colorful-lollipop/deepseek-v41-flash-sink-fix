#!/usr/bin/env python3
"""Standalone stdlib-only safetensors shard patcher for DeepSeek-V4.1-Flash Layer-8 mHC Stream-2 Gate.

Modifies ONLY row 6 of `layers.8.hc_attn_fn` (FP32, shape [24, 20480]) inside the single safetensors shard
referenced by `model.safetensors.index.json`, hardlinking all unchanged shards into an isolated output directory,
and performs strict byte-level & FP32 ULP verification!

Zero third-party dependencies (pure Python 3 standard library: array, hashlib, json, os, pathlib, shutil, struct).
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

TENSOR_NAME = "layers.8.hc_attn_fn"
EXPECTED_SHAPE = [24, 20480]
TARGET_ROW = 6
ROW_LEN = 20480
ROW_BYTES = ROW_LEN * 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def locate_tensor_in_shard(shard_path: Path, tensor_name: str) -> tuple[int, int]:
    """Return (absolute_byte_offset_of_row6, header_end) after validating safetensors header."""
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    meta = header[tensor_name]
    if meta["dtype"] != "F32":
        raise ValueError(f"Expected F32 for {tensor_name}, got {meta['dtype']}")
    if meta["shape"] != EXPECTED_SHAPE:
        raise ValueError(f"Expected shape {EXPECTED_SHAPE}, got {meta['shape']}")
    data_start = 8 + header_len
    t_begin, t_end = meta["data_offsets"]
    if t_end - t_begin != EXPECTED_SHAPE[0] * ROW_BYTES:
        raise ValueError(f"Unexpected tensor byte length: {t_end - t_begin}")
    row6_abs = data_start + t_begin + TARGET_ROW * ROW_BYTES
    return row6_abs, data_start


def patch_model_dir(src_dir: Path, dst_dir: Path, delta_path: Path, expected_delta_sha: str | None = None) -> dict:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    if src_dir == dst_dir:
        raise ValueError("Refusing to patch source model directory in place!")
    if dst_dir.exists() and any(dst_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {dst_dir}")

    delta_bytes = delta_path.read_bytes()
    if len(delta_bytes) != ROW_BYTES:
        raise ValueError(f"Delta file must be {ROW_BYTES} bytes (20480 little-endian FP32s), got {len(delta_bytes)}")
    delta_sha = hashlib.sha256(delta_bytes).hexdigest()
    if expected_delta_sha and delta_sha != expected_delta_sha:
        raise ValueError(f"Delta SHA256 mismatch: got {delta_sha}, expected {expected_delta_sha}")

    delta_arr = array.array("f")
    delta_arr.frombytes(delta_bytes)
    if sys.byteorder != "little":
        delta_arr.byteswap()

    index_path = src_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard_rel = index["weight_map"][TENSOR_NAME]
    src_shard = src_dir / shard_rel
    if not src_shard.is_file():
        raise FileNotFoundError(f"Shard not found: {src_shard}")

    row6_offset, _ = locate_tensor_in_shard(src_shard, TENSOR_NAME)
    src_shard_sha = sha256_file(src_shard)
    src_shard_size = src_shard.stat().st_size

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Hardlink or symlink all unchanged files; copy ONLY the single target shard!
    for entry in sorted(src_dir.iterdir()):
        dst_entry = dst_dir / entry.name
        if entry.name == shard_rel:
            shutil.copyfile(entry, dst_entry)
        elif entry.is_dir():
            os.symlink(entry, dst_entry)
        else:
            try:
                os.link(entry, dst_entry)
            except OSError:
                os.symlink(entry, dst_entry)

    dst_shard = dst_dir / shard_rel
    with dst_shard.open("r+b") as f:
        f.seek(row6_offset)
        orig_bytes = f.read(ROW_BYTES)
        orig_arr = array.array("f")
        orig_arr.frombytes(orig_bytes)
        if sys.byteorder != "little":
            orig_arr.byteswap()

        new_arr = array.array("f", (orig_arr[i] + delta_arr[i] for i in range(ROW_LEN)))
        out_arr = array.array("f", new_arr)
        if sys.byteorder != "little":
            out_arr.byteswap()
        f.seek(row6_offset)
        f.write(out_arr.tobytes())
        f.flush()
        os.fsync(f.fileno())

    # Strict byte-level verification:
    # 1. File sizes identical
    assert dst_shard.stat().st_size == src_shard_size
    # 2. Every byte BEFORE row6_offset and AFTER row6_offset + ROW_BYTES is 100% bit-identical!
    with src_shard.open("rb") as fs, dst_shard.open("rb") as fd:
        # Check prefix in 4 MiB chunks
        rem = row6_offset
        while rem > 0:
            n = min(rem, 4 << 20)
            assert fs.read(n) == fd.read(n), "Prefix mismatch before row 6!"
            rem -= n
        # Read back row 6 and verify exact FP32 sum
        s_row = array.array("f")
        s_row.frombytes(fs.read(ROW_BYTES))
        d_row = array.array("f")
        d_row.frombytes(fd.read(ROW_BYTES))
        if sys.byteorder != "little":
            s_row.byteswap()
            d_row.byteswap()
        nnz = 0
        diff_sq = 0.0
        max_abs = 0.0
        for i in range(ROW_LEN):
            expected_val = struct.unpack("<f", struct.pack("<f", s_row[i] + delta_arr[i]))[0]
            assert d_row[i] == expected_val, f"FP32 mismatch at col {i}: {d_row[i]} != {expected_val}"
            if delta_arr[i] != 0.0:
                nnz += 1
                diff = d_row[i] - s_row[i]
                diff_sq += diff * diff
                max_abs = max(max_abs, abs(diff))
        # Check suffix in 4 MiB chunks
        while True:
            bs = fs.read(4 << 20)
            bd = fd.read(4 << 20)
            assert bs == bd, "Suffix mismatch after row 6!"
            if not bs:
                break

    dst_shard_sha = sha256_file(dst_shard)
    orig_l2 = math.sqrt(sum(x * x for x in s_row))
    new_l2 = math.sqrt(sum(x * x for x in d_row))
    delta_l2 = math.sqrt(diff_sq)

    receipt = {
        "tensor": TENSOR_NAME,
        "row": TARGET_ROW,
        "shard": shard_rel,
        "row6_byte_offset": row6_offset,
        "shard_size_bytes": src_shard_size,
        "src_shard_sha256": src_shard_sha,
        "dst_shard_sha256": dst_shard_sha,
        "delta_file": str(delta_path),
        "delta_sha256": delta_sha,
        "nnz_coords": nnz,
        "orig_row6_l2": round(orig_l2, 6),
        "new_row6_l2": round(new_l2, 6),
        "actual_delta_l2": round(delta_l2, 6),
        "rel_delta_l2_pct": round(100.0 * delta_l2 / orig_l2, 3),
        "max_abs_delta": round(max_abs, 6),
        "byte_verified_outside_row6": True,
    }
    (dst_dir / "PATCH_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="Original read-only model directory")
    ap.add_argument("--dst", required=True, type=Path, help="New isolated output directory for patched model")
    ap.add_argument("--delta", required=True, type=Path, help="81,920-byte little-endian FP32 delta vector")
    ap.add_argument("--delta-sha256", default=None, help="Optional expected SHA256 of delta file")
    args = ap.parse_args()
    receipt = patch_model_dir(args.src, args.dst, args.delta, args.delta_sha256)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
