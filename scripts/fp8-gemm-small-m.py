"""Probe: is the verify's fp8 GEMM cost the 128-row tile? (2026-11-22)

The captured verify (k+1 = 4 rows) batches its projections through
`_fp8_gemm_kernel`, whose AOT tile is `GEMM_BLOCK_M = 128`: every call pads 4
rows into a 128-row MMA tile. S1's CUPTI table measures 28.78 ms/step over 80
calls (360 us/call) against the plain split-K m=1 path's 4.31 ms/step (~54
us/call) on identical weight bytes.

This probe JIT-compiles the same kernel source at BLOCK_M in {128, 32, 16, 8}
for m=4 on the four real projection shapes, checks bit-exactness of the f32
output against the 128 tile (BLOCK_K is unchanged, so per-row K accumulation
order must not move), and times the m=1 split-K gemv pair as the floor.

Vehicle caveat, binding for anyone quoting a number: it runs in the FreeToken
reference venv (torch 2.14.1+cu130, triton 3.8.0) because the devshell's
pythonEnv torch is CPU-only. That is a JIT lowering, not the committed AOT
cubin (nixpkgs triton 3.7.1 lowers without divisibility attrs; see
OPTIMIZATION.md's toolchain fact). Use the small-M/128 ratio to project onto
the CUPTI baseline (360 us/call) and gate any engine change on the Rust-side
cubin A/B as usual.

Weight instances rotate per launch (8 per shape) so L2 cannot serve repeats;
the engine reads each weight once per step with the expert copy flushing L2.

Run:
  PYTHONPATH=python .model-cache/bench/FreeToken/.venv/bin/python \
    scripts/fp8-gemm-small-m.py
"""

from __future__ import annotations

import sys

import torch
import triton

from ferrum_kernel.fp8_linear import (
    FP8,
    GEMM_BLOCK_K,
    GEMM_BLOCK_N,
    GEMM_STAGES,
    GEMM_WARPS,
    _fp8_gemm_kernel,
    fp8_gemv,
)

SHAPES = [
    ("gdn qkvz", 12288, 2048, 30),
    ("gdn o", 2048, 4096, 30),
    ("attn qkv", 5120, 2048, 10),
    ("attn o", 2048, 4096, 10),
]

VARIANTS = [(128, 8), (32, 8), (32, 4), (16, 8), (16, 4), (8, 4)]
INSTANCES = 8
WARMUP = 16
REPS = 160


def make_case(name: str, n: int, k: int, calls: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(hash(name) % 2**31)
    a = torch.randn((4, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    ws = [
        torch.randn((n, k), device="cuda", generator=gen).clamp(-2, 2).to(FP8)
        for _ in range(INSTANCES)
    ]
    scales = [
        torch.rand(n, device="cuda", generator=gen) + 0.5 for _ in range(INSTANCES)
    ]
    out = torch.empty((4, n), device="cuda", dtype=torch.float32)
    return {"name": name, "n": n, "k": k, "calls": calls, "a": a, "ws": ws,
            "scales": scales, "out": out}


def launch(case: dict, bm: int, warps: int, widx: int) -> None:
    n, k = case["n"], case["k"]
    grid = (triton.cdiv(4, bm), triton.cdiv(n, GEMM_BLOCK_N))
    _fp8_gemm_kernel[grid](
        case["a"], case["ws"][widx], case["scales"][widx], case["out"],
        4, n, k,
        case["a"].stride(0), case["a"].stride(1),
        case["ws"][widx].stride(0), case["ws"][widx].stride(1),
        case["out"].stride(0), case["out"].stride(1),
        BLOCK_M=bm, BLOCK_N=GEMM_BLOCK_N, BLOCK_K=GEMM_BLOCK_K,
        num_warps=warps, num_stages=GEMM_STAGES,
    )


def time_variant(case: dict, bm: int, warps: int) -> float:
    for i in range(WARMUP):
        launch(case, bm, warps, i % INSTANCES)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(REPS):
        launch(case, bm, warps, i % INSTANCES)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / REPS


def time_gemv(case: dict) -> float:
    vec = case["a"][0].contiguous()
    outs = [torch.empty(case["n"], device="cuda", dtype=torch.float32)
            for _ in range(INSTANCES)]
    parts = [torch.empty((case["part_rows"], case["n"]), device="cuda",
                         dtype=torch.float32) for _ in range(INSTANCES)]
    def one(i: int) -> None:
        fp8_gemv(vec, case["ws"][i], case["scales"][i], outs[i], parts[i])
    n_kb = triton.cdiv(case["k"], 128)
    n_tiles = triton.cdiv(case["n"], 16)
    split = max(1, min(1536 // n_tiles, n_kb))
    split = 1 << (split.bit_length() - 1)
    for i in range(WARMUP):
        one(i % INSTANCES)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(REPS):
        one(i % INSTANCES)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / REPS


def main() -> int:
    if not torch.cuda.is_available():
        print("probe needs the GPU (FreeToken reference venv)", file=sys.stderr)
        return 1
    torch.cuda.init()
    dev = torch.cuda.get_device_properties(0)
    print(f"device {dev.name} sm_{dev.major}{dev.minor} L2 {dev.L2_cache_size >> 20} MiB")
    cases = []
    for name, n, k, calls in SHAPES:
        case = make_case(name, n, k, calls)
        n_kb = triton.cdiv(k, 128)
        n_tiles = triton.cdiv(n, 16)
        split = max(1, min(1536 // n_tiles, n_kb))
        split = 1 << (split.bit_length() - 1)
        case["part_rows"] = split
        cases.append(case)

    header = (f"{'shape':<9} {'calls':>5} {'w MiB':>7} {'gemv m=1':>9} "
              + " ".join(f"{'bm'+str(bm)+'w'+str(w):>9}" for bm, w in VARIANTS))
    print(header)
    totals = {v: 0.0 for v in VARIANTS}
    gemv_total = 0.0
    for case in cases:
        w_mib = case["n"] * case["k"] / 2**20
        gemv_us = time_gemv(case)
        gemv_total += gemv_us * case["calls"]
        row = [f"{case['name']:<9}", f"{case['calls']:>5}", f"{w_mib:>7.1f}",
               f"{gemv_us:>8.1f}u"]
        for bm, warps in VARIANTS:
            us = time_variant(case, bm, warps)
            totals[(bm, warps)] += us * case["calls"]
            row.append(f"{us:>8.1f}u")
        print(" ".join(row))
        torch.cuda.synchronize()

    ref = totals[(128, 8)]
    print()
    print(f"fp8 stage ms/step at m=4 (calls weighted), CUPTI committed baseline 28.78:")
    print(f"{'variant':<10} {'ms/step':>8} {'x128':>6} {'proj CUPTI':>11}")
    for bm, warps in VARIANTS:
        ms = totals[(bm, warps)] / 1000.0
        ratio = totals[(bm, warps)] / ref
        print(f"bm{bm}w{warps:<5} {ms:>8.2f} {ratio:>6.2f} {28.78 * ratio:>10.2f}")
    print(f"gemv pair  {gemv_total / 1000.0:>8.2f} (m=1 floor, plain step measures 4.31)")

    print()
    print("bit-exact vs the bm128 tile at m=4 (f32 out, BLOCK_K unchanged):")
    ok_all = True
    for case in cases:
        for bm, warps in VARIANTS:
            if bm == 128:
                continue
            launch(case, bm, warps, 0)
            got = case["out"].clone()
            launch(case, 128, 8, 0)
            exact = torch.equal(got, case["out"])
            ok_all = ok_all and exact
            if not exact:
                print(f"  {case['name']} bm{bm}w{warps}: MISMATCH")
    print(f"  all small-M variants bit-exact: {ok_all}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
