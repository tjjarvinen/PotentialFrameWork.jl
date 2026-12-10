"""Export the hash-verified MP-0 Medium checkpoint for the CPU Symmetrix subset."""
import argparse
import json
from pathlib import Path

import torch
from symmetrix.extract_mace_data import extract_mace_data

from torch_baseline import CHECKPOINTS, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--points", type=int, default=65536)
    args = parser.parse_args()
    if sha(args.checkpoint) != CHECKPOINTS["mace-mp-0-medium"][1]:
        parser.error("checkpoint does not match the pinned MP-0 Medium SHA-256")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    model = extract_mace_data(str(args.checkpoint), num_spline_points=args.points)
    with args.output.open("w") as stream:
        json.dump(model, stream, separators=(",",":"))


if __name__ == "__main__":
    main()
