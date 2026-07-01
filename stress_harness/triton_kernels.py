from __future__ import annotations

import torch
from stress_harness.workloads import WorkloadSpec

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - depends on environment
    triton = None
    tl = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _check_triton_available() -> None:
    if triton is None or tl is None:
        raise RuntimeError(f"Triton is required for the triton_matmul workload: {_IMPORT_ERROR}")


if triton is not None and tl is not None:

    @triton.autotune(
        configs=[
            # These two tile shapes are intentionally small in number: enough to cover
            # a common mid-sized and larger GEMM regime without turning the take-home
            # into a full tuning exercise.
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        # The grouped launch order improves L2 reuse by scheduling nearby output tiles
        # together instead of sweeping the full N dimension for each M tile.
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        # Each program instance walks A by rows and B by columns so the inner K loop
        # consumes contiguous blocks from both inputs before accumulating into registers.
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] + k * BLOCK_K < K)
            b_mask = (offs_k[:, None] + k * BLOCK_K < K) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs + k * BLOCK_K * stride_ak, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs + k * BLOCK_K * stride_bk, mask=b_mask, other=0.0)
            accumulator = tl.dot(a, b, accumulator)

        c = accumulator.to(tl.float32)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def run_triton_matmul(*, size: int, dtype: torch.dtype, device: torch.device) -> WorkloadSpec:
    _check_triton_available()
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Unsupported dtype for Triton matmul workload")

    # This workload assumes square, contiguous inputs to keep the kernel compact and the
    # stress profile easy to reason about for a take-home exercise.
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    c = torch.empty((size, size), device=device, dtype=torch.float32)
    reference = torch.matmul(a.float(), b.float())

    def step():
        # One program instance computes one output tile, so the grid is the number of
        # tiles required to cover the full MxN output matrix.
        grid = lambda meta: (triton.cdiv(size, meta["BLOCK_M"]) * triton.cdiv(size, meta["BLOCK_N"]),)
        _matmul_kernel[grid](
            a,
            b,
            c,
            size,
            size,
            size,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
        )
        return c

    def throughput(duration_s: float) -> float:
        return (2.0 * size * size * size) / duration_s

    def validate(result: torch.Tensor) -> bool:
        return torch.allclose(result, reference, atol=1e-2, rtol=1e-2)

    return WorkloadSpec(
        device=device,
        step=step,
        throughput=throughput,
        validate=validate,
        validation_description="Compare Triton result against torch.matmul in float32.",
        description="Custom Triton tiled matmul designed to drive compute throughput.",
        throughput_unit="FLOP/s",
    )
