"""Qualify FreeToken's real Qwen3.5 MTP path: token identity, accept rate, tok/s.

This is a probe script, not part of the serving runtime. It imports an external
FreeToken checkout and drives its offline LLM API, so no upstream source is
vendored or edited. One arm runs in one process; the wrapper starts them one at
a time so the 8 GiB device and the host expert banks are never shared.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def stats(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.fmean(values) if values else 0.0,
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
    }


def compare_tokens(plain: list[int], spec: list[int]) -> dict[str, Any]:
    first = next((i for i, (a, b) in enumerate(zip(plain, spec)) if a != b), None)
    if first is None and len(plain) != len(spec):
        first = min(len(plain), len(spec))
    return {
        "exact": first is None and len(plain) == len(spec),
        "first_mismatch": first,
        "plain_len": len(plain),
        "spec_len": len(spec),
    }


def _numbers(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            out.append(float(value))
    return out


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    if "predicted_per_second" not in out:
        ms = out.get("predicted_ms", 0.0)
        steps = max(float(out.get("predicted_n", 0)) - 1.0, 0.0)
        out["predicted_per_second"] = steps / (float(ms) / 1000.0) if ms else 0.0
    return out


def annotate_verify_steps(row: dict[str, Any], k: int) -> dict[str, Any]:
    """Add the scheduler verify-step count and its per-step latency to one raw row."""
    out = dict(row)
    drafts = int(out.get("draft_n", 0))
    if k > 0 and drafts > 0:
        steps = drafts / k
        out["verify_steps"] = steps
        out["spec_ms_per_step"] = float(out.get("predicted_ms", 0.0)) / steps
    return out


def comparable_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match between plain and spec arms; only k is arm-specific."""
    return {key: value for key, value in config.items() if key != "k"}


def config_mismatches(
    plain: dict[str, Any], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    left, right = comparable_config(plain), comparable_config(spec)
    keys = sorted(set(left) | set(right))
    return [
        {"field": key, "plain": left.get(key), "spec": right.get(key)}
        for key in keys
        if left.get(key) != right.get(key)
    ]


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [normalize_row(row) for row in rows]
    rates = [
        float(row["draft_n_accepted"]) / float(row["draft_n"])
        for row in rows
        if row.get("draft_n", 0)
    ]
    drafted = [int(row.get("draft_n", 0)) for row in rows]
    accepted = [int(row.get("draft_n_accepted", 0)) for row in rows]
    return {
        "reps": len(rows),
        "tok_s": stats(_numbers(rows, "predicted_per_second")),
        "predicted_n": stats(_numbers(rows, "predicted_n")),
        "prompt_n": stats(_numbers(rows, "prompt_n")),
        "draft_n": {**stats([float(x) for x in drafted]), "total": sum(drafted)},
        "draft_n_accepted": {**stats([float(x) for x in accepted]), "total": sum(accepted)},
        "accept_rate": stats(rates),
        "verify_steps": stats(_numbers(rows, "verify_steps")),
        "spec_ms_per_step": stats(_numbers(rows, "spec_ms_per_step")),
    }


def build_comparison(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    exact = [p for p in pairs if p["tokens"]["exact"]]
    ratios_all = [p["spec_tps"] / p["plain_tps"] for p in pairs if p["plain_tps"] > 0]
    ratios_exact = [p["spec_tps"] / p["plain_tps"] for p in exact if p["plain_tps"] > 0]
    return {
        "reps": len(pairs),
        "exact_reps": len(exact),
        "publishable": len(exact) == len(pairs) and len(pairs) > 0,
        "first_mismatches": [p["tokens"]["first_mismatch"] for p in pairs],
        "ratio_all": stats(ratios_all),
        "ratio_exact": stats(ratios_exact),
        "spec_accept_rate": stats([
            p.get("spec_summary", {}).get("accept_rate", {}).get("mean", 0.0)
            for p in pairs
        ]),
    }


def self_test() -> None:
    s = stats([1.0, 3.0])
    assert s["n"] == 2 and s["mean"] == 2.0 and s["min"] == 1.0 and s["max"] == 3.0
    assert abs(s["sd"] - math.sqrt(2.0)) < 1e-12
    assert compare_tokens([1, 2, 3], [1, 2, 3])["exact"] is True
    assert compare_tokens([1, 2, 3], [1, 9, 3])["first_mismatch"] == 1
    assert compare_tokens([1, 2], [1, 2, 3])["exact"] is False
    summary = build_summary([
        {"predicted_per_second": 10.0, "draft_n": 12, "draft_n_accepted": 6},
        {"predicted_per_second": 20.0, "draft_n": 8, "draft_n_accepted": 4},
    ])
    assert summary["tok_s"]["mean"] == 15.0
    assert abs(summary["accept_rate"]["mean"] - 0.5) < 1e-12
    assert summary["draft_n"]["total"] == 20
    normalized = normalize_row({"predicted_n": 128, "predicted_ms": 1000.0})
    assert normalized["predicted_per_second"] == 127.0
    annotated = annotate_verify_steps(
        {"predicted_ms": 3497.0, "draft_n": 99}, k=3
    )
    assert annotated["verify_steps"] == 33.0
    assert abs(annotated["spec_ms_per_step"] - 3497.0 / 33.0) < 1e-12
    assert comparable_config({"k": 0, "cache_slots": 384}) == {"cache_slots": 384}
    assert config_mismatches(
        {"k": 0, "cache_slots": 384, "dtype": "bf16"},
        {"k": 3, "cache_slots": 2048, "dtype": "bf16"},
    ) == [{"field": "cache_slots", "plain": 384, "spec": 2048}]
    pair = {
        "tokens": compare_tokens([1, 2], [1, 2]),
        "plain_tps": 10.0,
        "spec_tps": 11.0,
        "spec_summary": summary,
    }
    assert build_comparison([pair])["ratio_exact"]["mean"] == 1.1
    assert build_comparison([pair])["publishable"] is True
    print("spec_qualify self-test ok")


def _commit(ref: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", ref, "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _dtype(name: str) -> Any:
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16}[name]


def run_arm(args: argparse.Namespace) -> int:
    ref = str(Path(args.ref).resolve())
    if not (Path(ref) / "python" / "freetoken").is_dir():
        raise SystemExit(f"[spec-qualify] not a FreeToken checkout: {ref}")
    sys.path.insert(0, str(Path(ref) / "python"))

    import torch
    import triton
    from freetoken import version as ft_version
    from freetoken.core import ReqStats, SamplingParams
    from freetoken.llm import LLM
    from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig

    rows: list[dict[str, Any]] = []
    original_finish = ReqStats.finish

    def record_finish(self: ReqStats, completion_tokens: int) -> dict[str, Any] | None:
        row = original_finish(self, completion_tokens)
        if row is not None:
            rows.append(dict(row))
        return row

    ReqStats.finish = record_finish

    draft_records: list[dict[str, Any]] = []
    if args.arm == "spec" and args.drafts:
        from freetoken.spec.mtp.proposer import MTPProposer
        import freetoken.spec.runner as runner_mod

        original_propose = MTPProposer.propose
        original_reject = runner_mod.reject

        def record_propose(self: Any, reqs: list[Any], rows: Any) -> Any:
            drafts = original_propose(self, reqs, rows)
            draft_records.append({
                "start": int(reqs[0].cached_len),
                "drafts": drafts[0].detach().cpu().tolist(),
            })
            return drafts

        def record_reject(logits: Any, drafts: Any, sample_args: Any, sampler: Any) -> Any:
            target, emitted = original_reject(logits, drafts, sample_args, sampler)
            if draft_records and "answers" not in draft_records[-1]:
                draft_records[-1]["answers"] = target[0].detach().cpu().tolist()
                draft_records[-1]["emitted"] = int(emitted[0].item())
            return target, emitted

        MTPProposer.propose = record_propose
        runner_mod.reject = record_reject

    prompt = Path(args.prompt_file).read_text().rstrip("\n")
    spec = args.arm == "spec"
    kwargs: dict[str, Any] = {
        "dtype": _dtype(args.dtype),
        "max_running_req": 1,
        "max_extend_tokens": args.prefill_budget,
        "moe_strategy": "offload",
        "expert_load": "serial",
        "moe_cache_size": args.cache_slots,
        "moe_cache_auto": False,
        "moe_prefill_overlap": args.prefill_overlap,
        "kv_reserve_tokens": 4096,
        "max_seq_len_override": args.seq_len,
        "attention_backend": args.attention_backend,
        "cuda_graph_max_bs": args.graph_bs,
        "mm": MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)),
        "use_pynccl": False,
        "speculative_algorithm": "mtp" if spec else None,
        "speculative_num_steps": args.k if spec else 0,
    }
    if args.memory_ratio is not None:
        kwargs["memory_ratio"] = args.memory_ratio
    params = SamplingParams(
        temperature=0.0,
        top_k=-1,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.tokens,
    )

    t0 = time.perf_counter()
    llm = LLM(model_path=args.model, **kwargs)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = llm.generate([prompt], [params])[0]
    generate_s = time.perf_counter() - t0
    rows[:] = [annotate_verify_steps(row, args.k if spec else 0) for row in rows]

    payload = {
        "arm": args.arm,
        "ref": {"path": ref, "commit": _commit(ref), "version": ft_version.__version__},
        "runtime": {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "config": {
            "model": args.model,
            "prompt_file": args.prompt_file,
            "prompt_chars": len(prompt),
            "tokens": args.tokens,
            "k": args.k if spec else 0,
            "cache_slots": args.cache_slots,
            "expert_load": "serial",
            "prefill_budget": args.prefill_budget,
            "seq_len": args.seq_len,
            "graph_bs": args.graph_bs,
            "dtype": args.dtype,
            "attention_backend": args.attention_backend,
            "memory_ratio": args.memory_ratio,
            "text_only": True,
            "greedy": True,
            "ignore_eos": True,
        },
        "wall": {"load_s": load_s, "generate_s": generate_s},
        "token_ids": result["token_ids"],
        "text": result["text"],
        "timings": rows,
        "summary": build_summary(rows),
        **({"drafts": draft_records} if args.drafts else {}),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "arm": args.arm,
        "tokens": len(payload["token_ids"]),
        "tok_s": payload["summary"]["tok_s"]["mean"],
        "accept_rate": payload["summary"]["accept_rate"]["mean"],
        "out": str(out),
    }))

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def run_contract(args: argparse.Namespace) -> int:
    ref = str(Path(args.ref).resolve())
    if not (Path(ref) / "tests" / "spec" / "test_verify_contract.py").is_file():
        raise SystemExit(f"[spec-qualify] no verify-contract test in {ref}")
    cmd = [
        sys.executable, "-m", "pytest",
        str(Path(ref) / "tests" / "spec" / "test_verify_contract.py"),
        "-k", args.filter, "-q",
    ]
    env = dict(os.environ)
    env["FREETOKEN_QWEN36_MODEL"] = args.model
    env["FREETOKEN_ALLOW_CUDA_MISMATCH"] = "1"
    result = subprocess.run(cmd, cwd=ref, env=env, capture_output=True, text=True, check=False)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    text = result.stdout + result.stderr
    passed = re.search(r"(\d+) passed", text)
    failed = re.search(r"(\d+) failed", text)
    payload = {
        "mode": "contract",
        "ref": {"path": ref, "commit": _commit(ref)},
        "model": args.model,
        "filter": args.filter,
        "command": cmd,
        "returncode": result.returncode,
        "passed": int(passed.group(1)) if passed else 0,
        "failed": int(failed.group(1)) if failed else 0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return result.returncode


def summarize(args: argparse.Namespace) -> int:
    def load_arm(paths: list[str]) -> dict[str, Any]:
        arms = [json.loads(Path(p).read_text()) for p in paths]
        return {
            "paths": paths,
            "tokens": [arm["token_ids"] for arm in arms],
            "summaries": [
                build_summary([
                    annotate_verify_steps(row, int(arm["config"].get("k", 0)))
                    for row in arm["timings"]
                ])
                for arm in arms
            ],
            "config": arms[0]["config"] if arms else {},
            "configs": [arm["config"] for arm in arms],
            "ref": arms[0]["ref"] if arms else {},
            "runtime": arms[0]["runtime"] if arms else {},
        }

    plain = load_arm(args.plain)
    spec = load_arm(args.spec)
    if len(plain["tokens"]) != len(spec["tokens"]):
        raise SystemExit("[spec-qualify] plain/spec rep counts differ")
    mismatches: list[dict[str, Any]] = []
    for arm, configs in (("plain", plain["configs"]), ("spec", spec["configs"])):
        for rep, config in enumerate(configs[1:], start=2):
            for mismatch in config_mismatches(configs[0], config):
                mismatches.append({"arm": arm, "rep": rep, **mismatch})
    for mismatch in config_mismatches(plain["config"], spec["config"]):
        mismatches.append({"arm": "plain/spec", "rep": 0, **mismatch})
    if mismatches:
        raise SystemExit(
            "[spec-qualify] arm configs differ; refusing to publish a ratio: "
            + json.dumps(mismatches)
        )
    pairs = [
        {
            "rep": i + 1,
            "tokens": compare_tokens(p, s),
            "plain_tps": plain["summaries"][i]["tok_s"]["mean"],
            "spec_tps": spec["summaries"][i]["tok_s"]["mean"],
            "plain_summary": plain["summaries"][i],
            "spec_summary": spec["summaries"][i],
        }
        for i, (p, s) in enumerate(zip(plain["tokens"], spec["tokens"]))
    ]
    comparison = build_comparison(pairs)
    payload = {
        "ref": plain["ref"],
        "runtime": plain["runtime"],
        "config": plain["config"],
        "arms": {
            "plain": build_summary([
                {"predicted_per_second": row["tok_s"]["mean"], "predicted_n": row["predicted_n"]["mean"],
                 "prompt_n": row["prompt_n"]["mean"], "draft_n": 0, "draft_n_accepted": 0}
                for row in plain["summaries"]
            ]),
            "spec": build_summary([
                {"predicted_per_second": row["tok_s"]["mean"], "predicted_n": row["predicted_n"]["mean"],
                 "prompt_n": row["prompt_n"]["mean"], "draft_n": row["draft_n"]["mean"],
                 "draft_n_accepted": row["draft_n_accepted"]["mean"],
                 "verify_steps": row["verify_steps"]["mean"],
                 "spec_ms_per_step": row["spec_ms_per_step"]["mean"]}
                for row in spec["summaries"]
            ]),
        },
        "comparison": comparison,
        "config_mismatches": mismatches,
        "reps": pairs,
        "raw_paths": {"plain": plain["paths"], "spec": spec["paths"]},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "publishable": comparison["publishable"],
        "exact_reps": comparison["exact_reps"],
        "plain_tok_s": payload["arms"]["plain"]["tok_s"]["mean"],
        "spec_tok_s": payload["arms"]["spec"]["tok_s"]["mean"],
        "ratio": comparison["ratio_exact"]["mean"],
        "accept_rate": comparison["spec_accept_rate"]["mean"],
        "out": str(out),
    }))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="run the pure-function checks and exit")
    sub = p.add_subparsers(dest="command")

    arm = sub.add_parser("arm", help="run one plain or speculative arm in this process")
    arm.add_argument("--arm", choices=("plain", "spec"), required=True)
    arm.add_argument("--ref", required=True, help="external FreeToken checkout")
    arm.add_argument("--model", required=True, help="HF snapshot passed to FreeToken")
    arm.add_argument("--prompt-file", required=True)
    arm.add_argument("--out", required=True)
    arm.add_argument("--tokens", type=int, default=128)
    arm.add_argument("--k", type=int, default=3)
    arm.add_argument("--cache-slots", type=int, default=1072)
    arm.add_argument("--prefill-budget", type=int, default=1024)
    arm.add_argument("--seq-len", type=int, default=4096)
    arm.add_argument("--graph-bs", type=int, default=1)
    arm.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    arm.add_argument("--attention-backend", default="auto")
    arm.add_argument("--memory-ratio", type=float, default=None,
                     help="override the reference's VRAM budget fraction (fit a large expert cache)")
    arm.add_argument("--drafts", action="store_true", help="record proposed drafts and verify answers")
    arm.add_argument("--prefill-overlap", action="store_true", default=False, help="enable MoE prefill overlap (requires 2*num_experts slots)")

    contract = sub.add_parser("contract", help="run upstream qwen3_5 verify-contract tests")
    contract.add_argument("--ref", required=True, help="external FreeToken checkout")
    contract.add_argument("--model", required=True, help="HF snapshot supplying the tokenizer")
    contract.add_argument("--out", required=True)
    contract.add_argument("--filter", default="qwen3_5 and triton and False")

    summary = sub.add_parser("summarize", help="compare plain and spec arm files")
    summary.add_argument("--plain", action="append", default=[])
    summary.add_argument("--spec", action="append", default=[])
    summary.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.command == "arm":
        return run_arm(args)
    if args.command == "contract":
        return run_contract(args)
    if args.command == "summarize":
        return summarize(args)
    p.error("choose an arm, summarize, or --self-test")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
