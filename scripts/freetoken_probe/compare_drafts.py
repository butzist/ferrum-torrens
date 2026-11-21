#!/usr/bin/env python3
"""Compare FreeToken and FerrumTorrens MTP drafts at the same cached length.

Both engines propose `k` drafts after the pending token at cached length `C`.
Aligning on `C` rather than step index keeps the comparison valid when the two
accept different numbers of drafts and therefore take different step counts.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_TRACE = re.compile(
    r"FERRUM_SPECSTEP start=(\d+) drafts=([\d,]*) answers=([\d,]*)"
)


def parse_trace(text: str) -> dict[int, dict[str, list[int]]]:
    """Parse FerrumTorrens trace lines into records keyed by cached length."""
    out: dict[int, dict[str, list[int]]] = {}
    for line in text.splitlines():
        m = _TRACE.search(line)
        if m is None:
            continue
        start = int(m.group(1))
        out[start] = {
            "drafts": _ints(m.group(2)),
            "answers": _ints(m.group(3)),
        }
    return out


def _ints(field: str) -> list[int]:
    return [int(x) for x in field.split(",") if x]


def compare(
    ft: list[dict[str, Any]],
    ours: dict[int, dict[str, list[int]]],
    k: int,
) -> dict[str, Any]:
    """Per-position agreement over the cached lengths present in both traces."""
    by_start = {int(row["start"]): row for row in ft}
    shared = sorted(set(by_start) & set(ours))
    drafts = [0] * k
    answers = [0] * (k + 1)
    mismatches: list[dict[str, Any]] = []
    for start in shared:
        a = [int(x) for x in by_start[start]["drafts"]]
        b = ours[start]["drafts"]
        for i in range(min(k, len(a), len(b))):
            if a[i] == b[i]:
                drafts[i] += 1
            elif len(mismatches) < 20:
                mismatches.append({
                    "start": start,
                    "position": i,
                    "freetoken": a[i],
                    "ferrum": b[i],
                    "target": (
                        by_start[start]["answers"][i]
                        if i < len(by_start[start]["answers"])
                        else None
                    ),
                })
        fa = [int(x) for x in by_start[start].get("answers", [])]
        oa = ours[start]["answers"]
        for j in range(min(k + 1, len(fa), len(oa))):
            if fa[j] == oa[j]:
                answers[j] += 1
    return {
        "ft_starts": len(by_start),
        "ferrum_starts": len(ours),
        "shared_starts": len(shared),
        "draft_agreements": drafts,
        "target_agreements": answers,
        "examples": mismatches,
    }


def self_test() -> None:
    trace = (
        "noise\n"
        "FERRUM_SPECSTEP start=10 drafts=1,2,3 answers=1,2,9,4\n"
        "FERRUM_SPECSTEP start=13 drafts=5,6,7 answers=5,6,7,8\n"
    )
    ours = parse_trace(trace)
    assert ours == {
        10: {"drafts": [1, 2, 3], "answers": [1, 2, 9, 4]},
        13: {"drafts": [5, 6, 7], "answers": [5, 6, 7, 8]},
    }
    ft = [
        {"start": 10, "drafts": [1, 2, 9], "answers": [1, 2, 9, 4]},
        {"start": 13, "drafts": [5, 6, 7], "answers": [5, 6, 7, 8]},
        {"start": 16, "drafts": [7, 8, 9], "answers": [7, 8, 9, 1]},
    ]
    result = compare(ft, ours, 3)
    assert result["ft_starts"] == 3
    assert result["ferrum_starts"] == 2
    assert result["shared_starts"] == 2
    assert result["draft_agreements"] == [2, 2, 1]
    assert result["target_agreements"] == [2, 2, 2, 2]
    assert result["examples"] == [
        {"start": 10, "position": 2, "freetoken": 9, "ferrum": 3, "target": 9}
    ]
    print("compare_drafts self-test ok")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--freetoken", help="FreeToken arm JSON with --drafts output")
    p.add_argument("--ferrum-log", help="FerrumTorrens log with FERRUM_SPECSTEP lines")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.freetoken or not args.ferrum_log:
        p.error("--freetoken and --ferrum-log are required")
    payload = json.loads(Path(args.freetoken).read_text())
    ft = payload.get("drafts", [])
    if not ft:
        p.error(f"{args.freetoken} has no draft records (run with --drafts)")
    ours = parse_trace(Path(args.ferrum_log).read_text())
    if not ours:
        p.error(f"{args.ferrum_log} has no FERRUM_SPECSTEP lines (set FERRUM_SPEC_TRACE=1)")
    result = compare(ft, ours, args.k)
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
