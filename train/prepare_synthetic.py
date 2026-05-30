from __future__ import annotations

import argparse
from pathlib import Path

from train.data import generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate expandable synthetic AEC training data.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_synthetic_dataset(args.out_dir, args.examples, args.seconds, seed=args.seed)
    print(f"Generated {args.examples} examples in {args.out_dir}")


if __name__ == "__main__":
    main()
