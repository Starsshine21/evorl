#!/usr/bin/env python
from dexjoco.scripts.value_infer_from_raw_npz import main
import tyro

if __name__ == '__main__':
    tyro.cli(main)
