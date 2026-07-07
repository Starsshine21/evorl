#!/usr/bin/env python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tyro

from lerobot.scripts.lerobot_value_infer import _write_columns_in_place


@dataclass
class Args:
    dataset_root: Path
    acp_npz: Path
    value_field: str = "complementary_info.value"
    advantage_field: str = "complementary_info.advantage"
    indicator_field: str = "complementary_info.acp_indicator"


def main(args: Args) -> None:
    payload = np.load(args.acp_npz)
    absolute_indices = np.asarray(payload["index"], dtype=np.int64)
    columns: dict[str, np.ndarray] = {
        args.value_field: np.asarray(payload["value"], dtype=np.float32),
        args.advantage_field: np.asarray(payload["advantage"], dtype=np.float32),
        args.indicator_field: np.asarray(payload["acp_indicator"], dtype=np.int64),
    }
    feature_infos: dict[str, dict[str, Any]] = {
        args.value_field: {"dtype": "float32", "shape": (1,), "names": None},
        args.advantage_field: {"dtype": "float32", "shape": (1,), "names": None},
        args.indicator_field: {"dtype": "int64", "shape": (1,), "names": None},
    }
    _write_columns_in_place(
        dataset_root=args.dataset_root,
        absolute_indices=absolute_indices,
        columns=columns,
        feature_infos=feature_infos,
    )
    print(f"wrote ACP annotations from {args.acp_npz} into {args.dataset_root}")
    print(f"frames={len(absolute_indices)} positive={int(columns[args.indicator_field].sum())}/{len(absolute_indices)}")


if __name__ == "__main__":
    tyro.cli(main)
