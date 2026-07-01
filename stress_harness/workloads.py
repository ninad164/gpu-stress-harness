from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class WorkloadSpec:
    device: torch.device
    step: Callable[[], torch.Tensor]
    throughput: Callable[[float], float]
    validate: Callable[[torch.Tensor], bool]
    validation_description: str
    description: str
    throughput_unit: str


def build_gemm_workload(*, size: int, dtype: torch.dtype, device: torch.device) -> WorkloadSpec:
    # A large square GEMM is the simplest way to push sustained dense compute.
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    reference = torch.matmul(a.float(), b.float())

    def step():
        return torch.matmul(a, b)

    def throughput(duration_s: float) -> float:
        return (2.0 * size * size * size) / duration_s

    def validate(result: torch.Tensor) -> bool:
        return torch.allclose(result.float(), reference, atol=5e-2, rtol=5e-2)

    return WorkloadSpec(
        device=device,
        step=step,
        throughput=throughput,
        validate=validate,
        validation_description="Compare mixed-precision GEMM output against float32 torch.matmul.",
        description="Square GEMM workload intended to saturate tensor cores or ALUs.",
        throughput_unit="FLOP/s",
    )


def build_attention_workload(
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_heads: int,
    dtype: torch.dtype,
    device: torch.device,
) -> WorkloadSpec:
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size must be divisible by num_heads")

    head_dim = hidden_size // num_heads
    # This shape mirrors multi-head attention and stresses both math and activation movement.
    shape = (batch_size, num_heads, seq_len, head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(head_dim)
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), scale=scale
    )

    def step():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)

    def throughput(duration_s: float) -> float:
        return (batch_size * num_heads * seq_len * seq_len * head_dim) / duration_s

    def validate(result: torch.Tensor) -> bool:
        return torch.allclose(result.float(), reference, atol=5e-2, rtol=5e-2)

    return WorkloadSpec(
        device=device,
        step=step,
        throughput=throughput,
        validate=validate,
        validation_description="Compare attention output against float32 scaled_dot_product_attention.",
        description="Attention-like workload with quadratic sequence interaction and large activation traffic.",
        throughput_unit="attention_elements/s",
    )


def build_mixed_precision_loop_workload(*, size: int, dtype: torch.dtype, device: torch.device) -> WorkloadSpec:
    if dtype == torch.float32:
        raise ValueError("mixed_precision_loop requires float16 or bfloat16 input")

    # Reusing the same tensors keeps the loop focused on sustained GPU execution instead of host setup work.
    layers = [
        torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
        for _ in range(4)
    ]
    x = torch.randn((size, size), device=device, dtype=dtype)
    reference_input = x.float()
    reference_layers = [layer.weight.float() for layer in layers]

    def step():
        out = x
        for layer in layers:
            out = torch.nn.functional.gelu(layer(out))
        return out

    def throughput(duration_s: float) -> float:
        flops_per_linear = 2.0 * size * size * size
        return (len(layers) * flops_per_linear) / duration_s

    def validate(result: torch.Tensor) -> bool:
        out = reference_input
        for weight in reference_layers:
            out = torch.nn.functional.gelu(torch.matmul(out, weight.t()))
        return torch.allclose(result.float(), out, atol=7e-2, rtol=7e-2)

    return WorkloadSpec(
        device=device,
        step=step,
        throughput=throughput,
        validate=validate,
        validation_description="Replay the stacked linear+GELU block in float32 and compare outputs.",
        description="Longer mixed-precision compute loop that stresses persistent execution and activation traffic.",
        throughput_unit="FLOP/s",
    )
