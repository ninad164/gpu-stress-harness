from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from stress_harness.artifacts import (
    build_summary,
    ensure_output_dir,
    write_metrics_csv,
    write_summary_json,
)
from stress_harness.logging_utils import configure_logging
from stress_harness.triton_kernels import run_triton_matmul
from stress_harness.workloads import (
    WorkloadSpec,
    build_attention_workload,
    build_gemm_workload,
    build_mixed_precision_loop_workload,
)


DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class HarnessConfig:
    workload: str
    size: int
    dtype: str
    iterations: int
    device_id: int
    batch_size: int
    seq_len: int
    num_heads: int
    warmup_iterations: int
    output_dir: str


def _validate_args(args) -> HarnessConfig:
    if args.size <= 0:
        raise ValueError("--size must be positive")
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.warmup_iterations < 0:
        raise ValueError("--warmup-iterations must be zero or positive")
    if args.batch_size <= 0 or args.seq_len <= 0 or args.num_heads <= 0:
        raise ValueError("--batch-size, --seq-len, and --num-heads must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this harness")
    if args.device_id < 0 or args.device_id >= torch.cuda.device_count():
        raise ValueError(f"--device-id must be between 0 and {torch.cuda.device_count() - 1}")
    if args.size % args.num_heads != 0 and args.workload == "attention":
        raise ValueError("--size must be divisible by --num-heads for the attention workload")

    return HarnessConfig(
        workload=args.workload,
        size=args.size,
        dtype=args.dtype,
        iterations=args.iterations,
        device_id=args.device_id,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_heads=args.num_heads,
        warmup_iterations=args.warmup_iterations,
        output_dir=str(args.output_dir),
    )


def _bytes_to_mb(value: int) -> float:
    return value / (1024 * 1024)


def _device_info(device: torch.device) -> dict:
    properties = torch.cuda.get_device_properties(device)
    return {
        "name": torch.cuda.get_device_name(device),
        "capability": f"{properties.major}.{properties.minor}",
        "total_memory_mb": _bytes_to_mb(properties.total_memory),
        "multi_processor_count": properties.multi_processor_count,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def _select_workload(config: HarnessConfig, device: torch.device, dtype: torch.dtype) -> WorkloadSpec:
    if config.workload == "gemm":
        return build_gemm_workload(size=config.size, dtype=dtype, device=device)
    if config.workload == "attention":
        return build_attention_workload(
            batch_size=config.batch_size,
            seq_len=config.seq_len,
            hidden_size=config.size,
            num_heads=config.num_heads,
            dtype=dtype,
            device=device,
        )
    if config.workload == "mixed_precision_loop":
        return build_mixed_precision_loop_workload(size=config.size, dtype=dtype, device=device)
    if config.workload == "triton_matmul":
        return run_triton_matmul(size=config.size, dtype=dtype, device=device)
    raise ValueError(f"Unsupported workload: {config.workload}")


def _run_once(workload: WorkloadSpec) -> tuple[float, float, float, bool]:
    torch.cuda.reset_peak_memory_stats(workload.device)
    start = time.perf_counter()
    result = workload.step()
    # CUDA kernels launch asynchronously, so explicit synchronization is required
    # to make the wall-clock timing reflect completed GPU work.
    torch.cuda.synchronize(workload.device)
    duration_s = time.perf_counter() - start
    peak_memory_mb = _bytes_to_mb(torch.cuda.max_memory_allocated(workload.device))
    return duration_s * 1000.0, workload.throughput(duration_s), peak_memory_mb, workload.validate(result)


def run_harness(args) -> None:
    config = _validate_args(args)
    output_dir = ensure_output_dir(Path(config.output_dir))
    logger = configure_logging(output_dir / "run.log")
    dtype = DTYPE_MAP[config.dtype]
    device = torch.device(f"cuda:{config.device_id}")
    torch.cuda.set_device(device)

    logger.info("Starting workload=%s on device=%s", config.workload, device)
    logger.info("Config: %s", asdict(config))

    workload = _select_workload(config, device, dtype)
    logger.info("Device info: %s", _device_info(device))
    logger.info("Workload intent: %s", workload.description)

    for index in range(config.warmup_iterations):
        # Warmup absorbs one-time costs such as kernel selection and allocator growth
        # so the timed iterations better reflect steady-state behavior.
        _run_once(workload)
        logger.info("Warmup iteration %d/%d complete", index + 1, config.warmup_iterations)

    metrics_rows: list[dict] = []
    validation_passed = True

    for index in range(config.iterations):
        duration_ms, throughput, peak_memory_mb, valid = _run_once(workload)
        validation_passed = validation_passed and valid
        row = {
            "iteration": index + 1,
            "duration_ms": round(duration_ms, 4),
            "throughput_value": round(throughput, 4),
            "throughput_unit": workload.throughput_unit,
            "peak_memory_mb": round(peak_memory_mb, 4),
            "validation_passed": valid,
        }
        metrics_rows.append(row)
        # Persisting metrics after each iteration makes partial results available if a long
        # stress run is interrupted by an OOM, driver reset, or manual stop.
        write_metrics_csv(output_dir / "metrics.csv", metrics_rows)
        logger.info(
            "Iteration %d/%d duration_ms=%.4f throughput=%.4f %s peak_memory_mb=%.4f valid=%s",
            index + 1,
            config.iterations,
            duration_ms,
            throughput,
            workload.throughput_unit,
            peak_memory_mb,
            valid,
        )

    validation = {
        "passed": validation_passed,
        "method": workload.validation_description,
    }
    notes = [
        workload.description,
        "Throughput units vary by workload and are documented in README.md.",
    ]
    summary = build_summary(
        config=asdict(config),
        device_info=_device_info(device),
        metrics_rows=metrics_rows,
        validation=validation,
        notes=notes,
    )

    write_summary_json(output_dir / "summary.json", summary)
    logger.info("Artifacts written: metrics=%s summary=%s", output_dir / "metrics.csv", output_dir / "summary.json")
    logger.info("Validation passed=%s", validation_passed)
