from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stress_harness.runner import run_harness


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run GPU stress workloads implemented with PyTorch and Triton."
    )
    parser.add_argument(
        "--workload",
        required=True,
        choices=["gemm", "attention", "mixed_precision_loop", "triton_matmul"],
        help="Workload name.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=2048,
        help="Matrix dimension or hidden size.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Tensor dtype.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of timed iterations.",
    )
    parser.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="CUDA device index.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Attention batch size.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="Attention sequence length.",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=8,
        help="Attention head count.",
    )
    parser.add_argument(
        "--warmup-iterations",
        type=int,
        default=2,
        help="Untimed warmup iterations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "latest",
        help="Artifact output directory.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        run_harness(args)
    except Exception as exc:  # pragma: no cover - surfaced to CLI user
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
