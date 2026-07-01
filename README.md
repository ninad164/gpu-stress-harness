# GPU Stress Harness

## Project Overview

GPU Stress Harness is a small command-line project for running a few GPU-heavy workloads with PyTorch and Triton.

Its primary purpose is to provide a simple, inspectable harness for:

- launching repeatable CUDA workloads
- timing iterations after warm-up
- checking outputs against reference implementations
- writing machine-readable run artifacts

This repository is intentionally scoped like a take-home assignment rather than a full benchmarking framework.

## Features

| Area | Implemented |
| --- | --- |
| Workloads | `gemm`, `attention`, `mixed_precision_loop`, `triton_matmul` |
| Triton support | Custom tiled matmul kernel in `stress_harness/triton_kernels.py` |
| Runner | CLI entry point with argument validation, warm-up, timing, validation, and artifact generation |
| Artifacts | `summary.json`, `metrics.csv`, and `run.log` in an output directory |

## Repository Structure

```text
gpu-stress-harness/
├── README.md                        # Project documentation
├── requirements.txt                 # Python dependencies
├── outputs/
│   └── latest/                      # Checked-in sample artifacts
└── stress_harness/
    ├── __init__.py                  # Package marker
    ├── artifacts.py                 # JSON and CSV artifact writing
    ├── cli.py                       # Argument parsing and CLI entry point
    ├── logging_utils.py             # File and console logging setup
    ├── runner.py                    # Harness orchestration, timing, validation
    ├── triton_kernels.py            # Custom Triton matmul workload
    └── workloads.py                 # PyTorch workload definitions
```

## Workloads

### `gemm`

- What it does: multiplies two square matrices with `torch.matmul`.
- Intended stress target: dense compute, especially tensor core or ALU-heavy execution depending on dtype and hardware.
- Implementation notes:
  - Reuses preallocated inputs for steady-state timing.
  - Computes throughput as `2 * N^3 / time`.
  - Validates against a float32 `torch.matmul` reference using `torch.allclose`.

### `attention`

- What it does: runs `torch.nn.functional.scaled_dot_product_attention` over synthetic query, key, and value tensors.
- Intended stress target: a mix of math throughput and activation movement, with quadratic sequence interaction.
- Implementation notes:
  - Uses `batch_size`, `seq_len`, `size`, and `num_heads` to define tensor shapes.
  - Requires `size` to be divisible by `num_heads`.
  - Validates against a float32 attention reference.

### `mixed_precision_loop`

- What it does: executes a small stack of linear layers with GELU activations in a loop.
- Intended stress target: sustained mixed-precision execution with repeated matrix multiplies and intermediate activations.
- Implementation notes:
  - Uses four `torch.nn.Linear` layers without bias.
  - Accepts `float16` or `bfloat16`; rejects `float32`.
  - Replays the same computation in float32 for validation.

### `triton_matmul`

- What it does: launches a custom Triton kernel for tiled square matrix multiplication.
- Intended stress target: dense compute through a custom kernel path instead of PyTorch's built-in matmul.
- Implementation notes:
  - Assumes square, contiguous inputs.
  - Writes results into a float32 output tensor.
  - Validates against float32 `torch.matmul`.

## Triton Kernel

The Triton kernel implements a tiled matrix multiplication with a small autotune configuration set. Each program instance computes one output tile, iterating over the reduction dimension in blocks.

Triton was used here to show a custom GPU kernel path in a compact form that fits the scope of the assignment. The implementation is meant to be understandable and testable rather than heavily tuned. It demonstrates tiling, grouped launch ordering, and output validation, but it should not be read as a production-grade GEMM kernel.

## CLI Usage

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Example Commands

```bash
python -m stress_harness.cli --workload gemm --size 2048 --dtype float16 --iterations 10
python -m stress_harness.cli --workload attention --size 1024 --batch-size 4 --seq-len 512 --num-heads 8
python -m stress_harness.cli --workload triton_matmul --size 2048 --dtype float16 --output-dir outputs/latest
```

### CLI Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `--workload` | string | required | Workload to run: `gemm`, `attention`, `mixed_precision_loop`, or `triton_matmul` |
| `--size` | int | `2048` | Matrix dimension or hidden size, depending on workload |
| `--dtype` | string | `float16` | Tensor dtype: `float16`, `bfloat16`, or `float32` |
| `--iterations` | int | `10` | Number of timed iterations |
| `--device-id` | int | `0` | CUDA device index |
| `--batch-size` | int | `4` | Attention batch size |
| `--seq-len` | int | `1024` | Attention sequence length |
| `--num-heads` | int | `8` | Attention head count |
| `--warmup-iterations` | int | `2` | Number of untimed warm-up iterations before measurement |
| `--output-dir` | path | `outputs/latest` | Directory where artifacts are written |

## Output Artifacts

Each run writes artifacts to the selected output directory.

| File | Purpose |
| --- | --- |
| `summary.json` | Run-level summary including config, device info, aggregate metrics, validation status, and notes |
| `metrics.csv` | Per-iteration metrics including duration, throughput, peak memory, and validation status |
| `run.log` | Timestamped log of configuration, device details, warm-up progress, iteration results, and artifact writes |

Notes:

- `metrics.csv` is rewritten after each iteration so partial results survive interrupted runs.
- Throughput units vary by workload and are recorded per row and in the summary.

## Design Decisions

- Workloads are separated from the runner so timing, validation, and artifact logic stay shared across implementations.
- A CLI keeps the project easy to run and inspect without adding service or UI complexity.
- JSON and CSV outputs make it straightforward to read results manually or process them with scripts.
- Warm-up iterations are run before timing to reduce one-time effects such as kernel selection and allocator growth.
- The implementation stays intentionally small to keep the core ideas visible.

## Validation

Correctness is checked on every timed iteration.

- `gemm` compares against float32 `torch.matmul`.
- `attention` compares against float32 `scaled_dot_product_attention`.
- `mixed_precision_loop` replays the stacked linear + GELU computation in float32.
- `triton_matmul` compares the Triton result against float32 `torch.matmul`.

Validation results are recorded in two places:

- `metrics.csv` includes a `validation_passed` field for each iteration.
- `summary.json` includes `validation_failures` and a `validation` object describing the validation method and overall pass/fail result.

The runner also validates input arguments before execution, including CUDA availability, device index bounds, positive iteration counts, and attention shape constraints.

## Known Limitations

- The project includes only a small set of workloads.
- Runtime metrics are limited to wall-clock duration, computed throughput, and peak allocated CUDA memory.
- The Triton kernel is intentionally simple and only covers square contiguous matmul inputs.
- The harness requires a CUDA-capable machine to execute workloads.
- This is not a full benchmarking suite: it does not include extensive profiling, result persistence across runs, or automatic parameter sweeps.

## Sample Output Artifacts

`outputs/latest/` contains sample files only.

- They illustrate the expected output schema and file structure.
- They are not real benchmark results.
- Running the CLI on a CUDA-enabled machine will generate real outputs for the selected workload and configuration.

## How to Run

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Run one of the workloads on a CUDA-capable machine.

Example:

```bash
python -m stress_harness.cli --workload gemm --size 2048 --dtype float16 --iterations 10
python -m stress_harness.cli --workload mixed_precision_loop --size 2048 --dtype bfloat16 --warmup-iterations 2
```
