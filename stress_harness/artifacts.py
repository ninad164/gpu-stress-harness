from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean


METRICS_FIELDNAMES = [
    "iteration",
    "duration_ms",
    "throughput_value",
    "throughput_unit",
    "peak_memory_mb",
    "validation_passed",
]


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRICS_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    *,
    config: dict,
    device_info: dict,
    metrics_rows: list[dict],
    validation: dict,
    notes: list[str],
) -> dict:
    durations = [row["duration_ms"] for row in metrics_rows]
    throughputs = [row["throughput_value"] for row in metrics_rows]
    peak_memories = [row["peak_memory_mb"] for row in metrics_rows]
    validation_failures = sum(0 if row["validation_passed"] else 1 for row in metrics_rows)
    throughput_unit = metrics_rows[0]["throughput_unit"] if metrics_rows else "units/s"

    return {
        "config": config,
        "device": device_info,
        "iterations": len(metrics_rows),
        "avg_duration_ms": mean(durations) if durations else 0.0,
        "min_duration_ms": min(durations) if durations else 0.0,
        "max_duration_ms": max(durations) if durations else 0.0,
        "avg_throughput_value": mean(throughputs) if throughputs else 0.0,
        "min_throughput_value": min(throughputs) if throughputs else 0.0,
        "max_throughput_value": max(throughputs) if throughputs else 0.0,
        "throughput_unit": throughput_unit,
        "last_peak_memory_mb": peak_memories[-1] if peak_memories else 0.0,
        "max_peak_memory_mb": max(peak_memories) if peak_memories else 0.0,
        "validation_failures": validation_failures,
        "validation": validation,
        "notes": notes,
    }


def write_summary_json(path: Path, summary: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
