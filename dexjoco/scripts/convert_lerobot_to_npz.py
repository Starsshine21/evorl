#!/usr/bin/env python3
"""Convert LeRobot dataset (Parquet with nested image binary + ACP info) to NPZ format.

This bypasses the slow parquet random access by loading all data into memory once
and saving as memory-mapped numpy arrays.

Usage:
    python convert_lerobot_to_npz.py \
        --root /path/to/lerobot_dataset \
        --output /path/to/output.npz \
        --acp-sidecar /path/to/acp_sidecar.npz  # optional
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image


def decode_image_bytes(img_struct: dict | bytes | bytearray | str) -> np.ndarray:
    """Decode image payload or image path to RGB numpy array."""
    if isinstance(img_struct, dict):
        img_bytes = img_struct.get("bytes", b"")
        img = Image.open(io.BytesIO(img_bytes))
    elif isinstance(img_struct, (bytes, bytearray)):
        img_bytes = img_struct
        img = Image.open(io.BytesIO(img_bytes))
    elif isinstance(img_struct, str):
        img = Image.open(img_struct)
    else:
        raise ValueError(f"Unknown image type: {type(img_struct)}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def load_parquet_data(root: Path) -> pl.DataFrame:
    """Load all parquet files from the data directory."""
    data_dir = root / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pq_files = sorted(data_dir.glob("*/*.parquet"))
    if not pq_files:
        # Try flat structure
        pq_files = sorted(data_dir.glob("*.parquet"))

    if not pq_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    print(f"Found {len(pq_files)} parquet files")
    start = time.time()
    dfs = [pl.read_parquet(f) for f in pq_files]
    df = pl.concat(dfs) if len(dfs) > 1 else dfs[0]
    elapsed = time.time() - start
    print(f"Loaded {df.shape[0]} rows in {elapsed:.1f}s")
    return df


def decode_images_batch(img_column: pl.Series, desc: str = "images") -> np.ndarray:
    """Decode a batch of images from polars Series."""
    total = len(img_column)
    print(f"Decoding {total} {desc}...")
    start = time.time()

    images = []
    for i, img_data in enumerate(img_column):
        if i % 5000 == 0 and i > 0:
            elapsed = time.time() - start
            rate = i / elapsed
            remaining = (total - i) / rate
            print(f"  {i}/{total} ({rate:.0f} img/s, ETA: {remaining:.0f}s)")
        images.append(decode_image_bytes(img_data))

    elapsed = time.time() - start
    print(f"  Done: {total} images in {elapsed:.1f}s ({total/elapsed:.0f} img/s)")
    return np.stack(images, axis=0)


def convert_to_npz(
    root: Path,
    output: Path,
    acp_sidecar: Path | None = None,
    save_images: bool = True,
) -> None:
    """Convert LeRobot dataset to NPZ format."""
    # Load metadata
    info_path = root / "meta" / "info.json"
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        print(f"Dataset: {info.get('total_episodes')} episodes, {info.get('total_frames')} frames")

    # Load parquet data
    df = load_parquet_data(root)

    # Sort by index to ensure correct ordering
    df = df.sort("index")

    print(f"\nColumns: {df.columns}")
    print(f"Shape: {df.shape}")

    # Extract non-image data
    data = {}

    # State and action
    data["state"] = np.array(df["observation.state"].to_list(), dtype=np.float32)
    data["action"] = np.array(df["action"].to_list(), dtype=np.float32)

    # Scalar columns
    for col in ["index", "episode_index", "frame_index", "task_index"]:
        if col in df.columns:
            data[col] = df[col].to_numpy()

    # Reward and done
    if "next.reward" in df.columns:
        data["reward"] = df["next.reward"].to_numpy().astype(np.float32)
    if "next.done" in df.columns:
        data["done"] = df["next.done"].to_numpy().astype(bool)

    # Timestamp
    if "timestamp" in df.columns:
        data["timestamp"] = df["timestamp"].to_numpy().astype(np.float32)

    # Decode images
    if save_images:
        data["base"] = decode_images_batch(df["observation.images.ego_right"], "base images")
        data["wrist"] = decode_images_batch(df["observation.images.wrist"], "wrist images")

    # ACP info from parquet
    if "complementary_info.value" in df.columns:
        data["value"] = df["complementary_info.value"].to_numpy().astype(np.float32)
        print(f"Value: min={data['value'].min():.4f}, max={data['value'].max():.4f}")

    if "complementary_info.advantage" in df.columns:
        data["advantage"] = df["complementary_info.advantage"].to_numpy().astype(np.float32)
        print(f"Advantage: min={data['advantage'].min():.4f}, max={data['advantage'].max():.4f}")

    if "complementary_info.acp_indicator" in df.columns:
        data["acp_indicator"] = df["complementary_info.acp_indicator"].to_numpy().astype(np.int64)
        unique, counts = np.unique(data["acp_indicator"], return_counts=True)
        print(f"ACP indicator distribution: {dict(zip(unique.tolist(), counts.tolist()))}")

    # Task (if available)
    if "task" in df.columns:
        task_col = df["task"]
        if task_col.dtype == pl.Utf8:
            data["task"] = task_col.to_numpy()

    # Episode success (compute from done or reward)
    if "episode_index" in df.columns:
        # Use last frame of each episode for success
        ep_col = df["episode_index"].to_numpy()
        if "next.done" in df.columns:
            done_col = df["next.done"].to_numpy()
            # Success = last done in episode is True
            episode_success = {}
            for i in range(len(ep_col)):
                episode_success[ep_col[i]] = done_col[i]
            data["episode_success"] = np.array(
                [episode_success.get(ep, False) for ep in ep_col], dtype=bool
            )

    # Save NPZ
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {output}")
    print(f"Data keys: {list(data.keys())}")
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}, size={v.nbytes / 1024**2:.1f}MB")

    np.savez_compressed(output, **data)
    print(f"Saved: {output} ({output.stat().st_size / 1024**2:.1f}MB)")

    # Also save ACP sidecar separately for OpenPI raw_npz_dataset compatibility
    if acp_sidecar and "acp_indicator" in data:
        acp_data = {
            "value": data.get("value", np.zeros_like(data["acp_indicator"], dtype=np.float32)),
            "advantage": data.get("advantage", np.zeros_like(data["acp_indicator"], dtype=np.float32)),
            "acp_indicator": data["acp_indicator"],
        }
        np.savez_compressed(acp_sidecar, **acp_data)
        print(f"Saved ACP sidecar: {acp_sidecar}")


def main():
    parser = argparse.ArgumentParser(description="Convert LeRobot dataset to NPZ")
    parser.add_argument("--root", type=Path, required=True, help="LeRobot dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Output NPZ path")
    parser.add_argument("--acp-sidecar", type=Path, default=None, help="ACP sidecar NPZ path")
    parser.add_argument("--no-images", action="store_true", help="Skip image decoding")
    args = parser.parse_args()

    convert_to_npz(args.root, args.output, args.acp_sidecar, not args.no_images)


if __name__ == "__main__":
    main()
