"""GPU-free compile check for the Triton kernels.

`triton.compile` with an explicit `GPUTarget` lowers and assembles a kernel
without a device, so kernel typos, bad constexpr arity and type errors surface
on the CPU-only box. It runs the real `ptxas` stage (nixpkgs cudatoolkit ships
one for sm_120), which is a host tool and needs no GPU; an earlier version
stubbed that stage out, but triton 3.7 changed the hook it used and the sandbox
ptxas is here now, so the stub is gone.

It proves the kernels *compile*, not that they are numerically right;
`selftest.py --device cuda` is the numerical gate and needs a real GPU. The
signature tables live in `signatures.py`, shared with `aot.py`, so this check and
the committed cubins always describe the same kernels.

    python -m ferrum_kernel.compile_check
"""

from __future__ import annotations

import dataclasses
import sys

import triton.language as tl
from triton.backends.nvidia.compiler import CUDAOptions
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

from .nvfp4_moe import (
    GEMV_BLOCK_KW,
    GEMV_BLOCK_N,
    REDUCE_BLOCK_N,
    _nvfp4_gemv_kernel,
    _nvfp4_grouped_gemm_kernel,
    _silu_mul_kernel,
    _sum_reduce_kernel,
)
from .moe_prefill import _moe_csr_count_kernel, _moe_csr_prefix_kernel, _moe_csr_scatter_kernel
from .offload import _ensure_experts_kernel, _index_copy_multi_kernel
from .attention import _paged_attention_decode_kernel, _paged_attention_decode_splitk_stage1_kernel, _paged_attention_decode_splitk_stage2_kernel
from .conv import _conv_decode_kernel, _conv_decode_pool_kernel, _conv_prefill_kernel
from .elementwise import (
    _argmax_last_kernel,
    _binary_kernel,
    _cast_bf16_f32_kernel,
    _cast_f32_bf16_kernel,
    _copy_strided_kernel,
    _moe_stage_copy_kernel,
    _index_select_rows_kernel,
    _gather_rows_kernel,
    _scatter_rows_kernel,
    _cumsum_dim0_kernel,
    _gdn_ratio_masks_kernel,
    _mul_mid_kernel,
    _scale_heads_kernel,
)
from .gdn import _gdn_decode_kernel, _gdn_decode_pool_kernel, _gdn_replay_kernel, _gdn_tri_solve_kernel
from .mrope import _mrope_gather_kernel
from .norm import _add_rmsnorm_kernel, _deinterleave_qnorm_kernel, _rmsnorm_gated_kernel
from .fp8_linear import (
    _fp8_gemm_kernel,
    _fp8_gemv_splitk_kernel,
    _fp8_splitk_reduce_kernel,
)
from .linear import _nvfp4_dense_gemv_kernel
from .shared_expert_nvfp4 import _shared_expert_nvfp4_phase1_kernel, _shared_expert_nvfp4_phase2_kernel
from .signatures import binary as _binary_sig
from .signatures import binary_constexprs
from .signatures import cast as _cast_sig, cast_constexprs
from .signatures import conv_decode as _conv_decode_sig
from .signatures import conv_decode_pool as _conv_decode_pool_sig
from .signatures import conv_prefill as _conv_prefill_sig
from .signatures import copy_strided as _copy_strided_sig, copy_strided_constexprs
from .signatures import moe_stage_copy as _moe_stage_copy_sig, moe_stage_copy_constexprs
from .signatures import deinterleave_qnorm as _deinterleave_qnorm_sig, deinterleave_qnorm_constexprs
from .signatures import index_select as _index_select_sig, index_select_constexprs
from .signatures import gather_rows as _gather_rows_sig, gather_rows_constexprs
from .signatures import scatter_rows as _scatter_rows_sig, scatter_rows_constexprs
from .signatures import cumsum_dim0 as _cumsum_dim0_sig, cumsum_dim0_constexprs
from .signatures import gdn_ratio_masks as _gdn_ratio_masks_sig, gdn_ratio_masks_constexprs
from .signatures import mul_mid as _mul_mid_sig, mul_mid_constexprs
from .signatures import scale_heads as _scale_heads_sig, scale_heads_constexprs
from .signatures import conv_decode_constexprs, conv_prefill_constexprs
from .signatures import fp8_gemm as _fp8_gemm_sig
from .signatures import fp8_gemm_constexprs, fp8_gemm_small_m_constexprs
from .signatures import fp8_gemv as _fp8_gemv_sig
from .signatures import fp8_gemv_constexprs, fp8_splitk_reduce_constexprs
from .signatures import fp8_splitk_reduce as _fp8_splitk_reduce_sig
from .signatures import gdn_decode as _gdn_decode_sig
from .signatures import gdn_decode_constexprs
from .signatures import gdn_decode_pool as _gdn_decode_pool_sig
from .signatures import gdn_replay as _gdn_replay_sig, gdn_replay_constexprs
from .signatures import gdn_tri_solve as _gdn_tri_solve_sig
from .signatures import gdn_tri_solve_constexprs
from .signatures import add_rmsnorm as _add_rmsnorm_sig
from .signatures import add_rmsnorm_constexprs
from .signatures import rmsnorm_gated as _rmsnorm_gated_sig
from .signatures import rmsnorm_gated_constexprs
from .signatures import gemv as _gemv_sig
from .signatures import grouped_gemm as _grouped_sig
from .signatures import grouped_down_constexprs, grouped_gate_up_constexprs
from .signatures import index_copy as _index_copy_sig
from .signatures import index_copy_constexprs, lru_constexprs
from .signatures import lru_ensure as _lru_sig
from .signatures import mrope_gather as _mrope_gather_sig
from .signatures import mrope_gather_constexprs
from .signatures import moe_csr_count as _moe_csr_count_sig
from .signatures import moe_csr_constexprs
from .signatures import moe_csr_prefix as _moe_csr_prefix_sig
from .signatures import moe_csr_scatter as _moe_csr_scatter_sig
from .signatures import nvfp4_dense_gemv as _nvfp4_dense_gemv_sig
from .signatures import nvfp4_dense_gemv_constexprs
from .signatures import paged_attention as _paged_attention_sig
from .signatures import paged_attention_constexprs
from .signatures import paged_attention_splitk_stage1 as _paged_attention_splitk_stage1_sig
from .signatures import paged_attention_splitk_stage1_constexprs, paged_attention_splitk_stage1_small_m_constexprs
from .signatures import paged_attention_splitk_stage2 as _paged_attention_splitk_stage2_sig
from .signatures import paged_attention_splitk_stage2_constexprs
from .signatures import reduce as _reduce_sig
from .signatures import silu as _silu_sig

# sm_120, the RTX 5060 Mobile this engine targets (DONE.md decision 1).
TARGET = GPUTarget("cuda", 120, 32)


def check(name: str, fn, signature: dict, constexprs: dict) -> None:
    options = {f.name: getattr(CUDAOptions(), f.name) for f in dataclasses.fields(CUDAOptions)}
    options["arch"] = "sm120"
    # sm_89+ has the fp8e4nv unit the scale pointers need.
    options["supported_fp8_dtypes"] = ("fp8e5", "fp8e4b15", "fp8e4nv")
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    kern = triton_compile(src, target=TARGET, options=options)
    print(f"{name}: {len(kern.asm['ptx'].splitlines())} ptx lines, "
          f"{len(kern.asm['cubin'])} cubin bytes, {kern.metadata.num_warps} warps")


def main() -> int:
    failures = 0
    # f32 activations out of ATen would be fp32; bf16 activations are the
    # serving shape, so check both and the bf16 store path.
    tl_dtypes = {"fp32": tl.float32, "bf16": tl.bfloat16}
    for a_dtype in tl_dtypes:
        for weighted in (False, True):
            label = f"gemv[{a_dtype}{',weighted' if weighted else ''}]"
            try:
                check(
                    label,
                    _nvfp4_gemv_kernel,
                    _gemv_sig(a_dtype, c_dtype=a_dtype),
                    {
                        # One hidden size and one intermediate size in a serving
                        # checkpoint; both are constexpr trip counts.
                        "K_WORDS": 256,
                        "BLOCK_N": GEMV_BLOCK_N,
                        "BLOCK_KW": GEMV_BLOCK_KW,
                        "MUL_WEIGHT": weighted,
                        # The down GEMV's activations have one row per route.
                        "A_ROW_IS_ROUTE": True,
                    },
                )
            except Exception as e:  # noqa: BLE001
                failures += 1
                print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check("silu_mul", _silu_mul_kernel, _silu_sig(), {"BLOCK_I": 256})
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"silu_mul FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check("sum_reduce", _sum_reduce_kernel, _reduce_sig(), {"top_k": 8, "BLOCK_N": REDUCE_BLOCK_N})
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"sum_reduce FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The prefill grouped GEMM (R10.2): the same kernel lowers for the gate/up
    # and the down constexpr set.
    for label, consts in (
        ("grouped_gate_up", grouped_gate_up_constexprs()),
        ("grouped_down", grouped_down_constexprs()),
    ):
        try:
            check(label, _nvfp4_grouped_gemm_kernel, _grouped_sig(), consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The staging pair from DONE.md decision 40 prerequisite 4.
    try:
        check("lru_ensure", _ensure_experts_kernel, _lru_sig(), lru_constexprs())
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"lru_ensure FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check("index_copy", _index_copy_multi_kernel, _index_copy_sig(), index_copy_constexprs())
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"index_copy FAILED: {type(e).__name__}: {str(e)[:200]}")
    for label, fn, sig, consts in (
        ("moe_csr_count", _moe_csr_count_kernel, _moe_csr_count_sig(), moe_csr_constexprs()),
        ("moe_csr_prefix", _moe_csr_prefix_kernel, _moe_csr_prefix_sig(), {}),
        ("moe_csr_scatter", _moe_csr_scatter_kernel, _moe_csr_scatter_sig(), moe_csr_constexprs()),
    ):
        try:
            check(label, fn, sig, consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check(
            "paged_attention",
            _paged_attention_decode_kernel,
            _paged_attention_sig(kv_dtype="fp32"),
            paged_attention_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"paged_attention FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The bf16-KV pool variant (TODO.md item 14): same body, bf16 K/V pointers.
    # i32 row gather: the device slot table maps router expert ids to slots.
    try:
        check("gather_rows_i32", _gather_rows_kernel, _gather_rows_sig("i32"), gather_rows_constexprs())
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"gather_rows_i32 FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check(
            "paged_attention_bf16",
            _paged_attention_decode_kernel,
            _paged_attention_sig(kv_dtype="bf16"),
            paged_attention_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"paged_attention_bf16 FAILED: {type(e).__name__}: {str(e)[:200]}")
    for label, sig, consts, fn in [
        ("paged_attention_splitk_stage1", _paged_attention_splitk_stage1_sig(kv_dtype="fp32"), paged_attention_splitk_stage1_constexprs(), _paged_attention_decode_splitk_stage1_kernel),
        ("paged_attention_splitk_stage1_bf16", _paged_attention_splitk_stage1_sig(kv_dtype="bf16"), paged_attention_splitk_stage1_constexprs(), _paged_attention_decode_splitk_stage1_kernel),
        ("paged_attention_splitk_stage1_small_m", _paged_attention_splitk_stage1_sig(kv_dtype="fp32"), paged_attention_splitk_stage1_small_m_constexprs(), _paged_attention_decode_splitk_stage1_kernel),
        ("paged_attention_splitk_stage1_bf16_small_m", _paged_attention_splitk_stage1_sig(kv_dtype="bf16"), paged_attention_splitk_stage1_small_m_constexprs(), _paged_attention_decode_splitk_stage1_kernel),
        ("paged_attention_splitk_stage2", _paged_attention_splitk_stage2_sig(), paged_attention_splitk_stage2_constexprs(), _paged_attention_decode_splitk_stage2_kernel),
    ]:
        try:
            check(label, fn, sig, consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The fused GDN decode step (TODO.md M5), one warp like the FLA reference.
    try:
        check(
            "gdn_decode",
            _gdn_decode_kernel,
            _gdn_decode_sig(),
            gdn_decode_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"gdn_decode FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The pooled GDN decode step: the same math addressing the slab by device slot.
    try:
        check(
            "gdn_decode_pool",
            _gdn_decode_pool_kernel,
            _gdn_decode_pool_sig(),
            gdn_decode_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"gdn_decode_pool FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The fused multi-row commit replay: one live slot, all accepted rows.
    try:
        check(
            "gdn_replay",
            _gdn_replay_kernel,
            _gdn_replay_sig(),
            gdn_replay_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"gdn_replay FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The fused GDN causal conv + silu (TODO.md item 19).
    try:
        check(
            "conv_decode",
            _conv_decode_kernel,
            _conv_decode_sig(),
            conv_decode_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        print(f"conv_decode FAILED: {type(e).__name__}: {str(e)[:200]}")
        failures += 1
    # The pooled conv decode step: the same math addressing the slab by slot.
    try:
        check(
            "conv_decode_pool",
            _conv_decode_pool_kernel,
            _conv_decode_pool_sig(),
            conv_decode_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        print(f"conv_decode_pool FAILED: {type(e).__name__}: {str(e)[:200]}")
        failures += 1
    # The chunked GDN causal conv + silu (prefill).
    try:
        check(
            "conv_prefill",
            _conv_prefill_kernel,
            _conv_prefill_sig(),
            conv_prefill_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        print(f"conv_prefill FAILED: {type(e).__name__}: {str(e)[:200]}")
        failures += 1
    # The prefill chunk triangular solve (OPTIMIZATION.md R9.3).
    try:
        check(
            "gdn_tri_solve",
            _gdn_tri_solve_kernel,
            _gdn_tri_solve_sig(),
            gdn_tri_solve_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"gdn_tri_solve FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The GDN prefill chunk helpers: the scan and the three broadcasts.
    for label, fn, sig, consts in (
        ("cumsum_dim0", _cumsum_dim0_kernel, _cumsum_dim0_sig(), cumsum_dim0_constexprs()),
        (
            "mrope_gather",
            _mrope_gather_kernel,
            _mrope_gather_sig(),
            mrope_gather_constexprs(),
        ),
        (
            "gdn_ratio_masks",
            _gdn_ratio_masks_kernel,
            _gdn_ratio_masks_sig(),
            gdn_ratio_masks_constexprs(),
        ),
        ("mul_mid", _mul_mid_kernel, _mul_mid_sig(), mul_mid_constexprs()),
        ("scale_heads", _scale_heads_kernel, _scale_heads_sig(), scale_heads_constexprs()),
    ):
        try:
            check(label, fn, sig, consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The fused add + RMSNorm (OPTIMIZATION.md R6: the norm launch tax).
    try:
        check(
            "add_rmsnorm",
            _add_rmsnorm_kernel,
            _add_rmsnorm_sig(),
            add_rmsnorm_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"add_rmsnorm FAILED: {type(e).__name__}: {str(e)[:200]}")
    # Fused gated RMSNorm (out = rmsnorm(x, w) * silu(z)).
    try:
        check(
            "rmsnorm_gated",
            _rmsnorm_gated_kernel,
            _rmsnorm_gated_sig(),
            rmsnorm_gated_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"rmsnorm_gated FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The generic elementwise set the cudarc tensor adapter needs (M7.1).
    for label, fn, sig, consts in (
        ("add_bf16", _binary_kernel, _binary_sig("bf16"), binary_constexprs(0)),
        ("mul_bf16", _binary_kernel, _binary_sig("bf16"), binary_constexprs(1)),
        ("add_f32", _binary_kernel, _binary_sig("fp32"), binary_constexprs(0)),
        ("mul_f32", _binary_kernel, _binary_sig("fp32"), binary_constexprs(1)),
        ("cast_bf16_f32", _cast_bf16_f32_kernel, _cast_sig("bf16", "fp32"), cast_constexprs()),
        ("cast_f32_bf16", _cast_f32_bf16_kernel, _cast_sig("fp32", "bf16"), cast_constexprs()),
        (
            "index_select_bf16",
            _index_select_rows_kernel,
            _index_select_sig("bf16"),
            index_select_constexprs(),
        ),
        (
            "gather_rows_bf16",
            _gather_rows_kernel,
            _gather_rows_sig("bf16"),
            gather_rows_constexprs(),
        ),
        (
            "gather_rows_f32",
            _gather_rows_kernel,
            _gather_rows_sig("fp32"),
            gather_rows_constexprs(),
        ),
        (
            "scatter_rows_bf16",
            _scatter_rows_kernel,
            _scatter_rows_sig("bf16"),
            scatter_rows_constexprs(),
        ),
        (
            "scatter_rows_f32",
            _scatter_rows_kernel,
            _scatter_rows_sig("fp32"),
            scatter_rows_constexprs(),
        ),
        (
            "moe_stage_copy",
            _moe_stage_copy_kernel,
            _moe_stage_copy_sig(),
            moe_stage_copy_constexprs(),
        ),
        (
            "deinterleave_qnorm",
            _deinterleave_qnorm_kernel,
            _deinterleave_qnorm_sig(),
            deinterleave_qnorm_constexprs(),
        ),
        (
            "copy_strided_bf16",
            _copy_strided_kernel,
            _copy_strided_sig("bf16"),
            copy_strided_constexprs(),
        ),
        (
            "copy_strided_f32",
            _copy_strided_kernel,
            _copy_strided_sig("fp32"),
            copy_strided_constexprs(),
        ),
        (
            "copy_strided_i32",
            _copy_strided_kernel,
            _copy_strided_sig("i32"),
            copy_strided_constexprs(),
        ),
        (
            "copy_strided_i64",
            _copy_strided_kernel,
            _copy_strided_sig("i64"),
            copy_strided_constexprs(),
        ),
        (
            "copy_strided_u8",
            _copy_strided_kernel,
            _copy_strided_sig("u8"),
            copy_strided_constexprs(),
        ),
    ):
        try:
            check(label, fn, sig, consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The dense NVFP4 GEMV the lm_head runs (TODO.md section 8 item 18).
    try:
        check(
            "nvfp4_dense_gemv",
            _nvfp4_dense_gemv_kernel,
            _nvfp4_dense_gemv_sig(),
            nvfp4_dense_gemv_constexprs(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"nvfp4_dense_gemv FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The fused shared-expert kernels (NVFP4).
    from .signatures import shared_expert_nvfp4_phase1 as _se_nvfp4_p1_sig
    from .signatures import shared_expert_nvfp4_phase1_constexprs as _se_nvfp4_p1_consts
    from .signatures import shared_expert_nvfp4_phase2 as _se_nvfp4_p2_sig
    from .signatures import shared_expert_nvfp4_phase2_constexprs as _se_nvfp4_p2_consts
    try:
        check(
            "shared_expert_nvfp4_phase1",
            _shared_expert_nvfp4_phase1_kernel,
            _se_nvfp4_p1_sig(),
            _se_nvfp4_p1_consts(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"shared_expert_nvfp4_phase1 FAILED: {type(e).__name__}: {str(e)[:200]}")
    try:
        check(
            "shared_expert_nvfp4_phase2",
            _shared_expert_nvfp4_phase2_kernel,
            _se_nvfp4_p2_sig(),
            _se_nvfp4_p2_consts(),
        )
    except Exception as e:  # noqa: BLE001
        failures += 1
        print(f"shared_expert_nvfp4_phase2 FAILED: {type(e).__name__}: {str(e)[:200]}")
    # The vendored W8A16 FP8 projections (TODO.md item 17, decision 82 slice 2).
    for label, fn, sig, consts in (
        ("fp8_gemv", _fp8_gemv_splitk_kernel, _fp8_gemv_sig(), fp8_gemv_constexprs()),
        (
            "fp8_splitk_reduce",
            _fp8_splitk_reduce_kernel,
            _fp8_splitk_reduce_sig(),
            fp8_splitk_reduce_constexprs(),
        ),
        ("fp8_gemm", _fp8_gemm_kernel, _fp8_gemm_sig(), fp8_gemm_constexprs()),
        (
            "fp8_gemm_small_m",
            _fp8_gemm_kernel,
            _fp8_gemm_sig(),
            fp8_gemm_small_m_constexprs(),
        ),
    ):
        try:
            check(label, fn, sig, consts)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"{label} FAILED: {type(e).__name__}: {str(e)[:200]}")
    print("FAIL" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())