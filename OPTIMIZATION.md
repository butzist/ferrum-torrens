# Optimization plan of record -- FerrumTorrens vs FreeToken

This file is the performance plan of record: the canonical standing, the gap
decomposition for plain **and** speculative decode, the ordered plan, and the
measured reference facts. Look here before re-running a probe or re-measuring
the reference.

It replaces the R1-R24 campaign file retired 2026-11-16 (DONE.md decision 170;
that narrative lives in DONE.md decisions 76-169 and in git history). The
speculative sections were rewritten 2026-11-22 from
`bench/spec-benchmark-profile-2026-11-22.md` (commit `3ac68c3`) and supersede
the decision 184-187 text that previously lived here; `DONE.md` keeps the
per-decision detail.

Hardware: RTX 5060 Laptop (26 SMs, 8 GiB, sm_120), 40 W enforced power cap
(50 W requested; this jail cannot change it, so every number here is 40 W).
Model: `Qwen3.6-35B-A3B-NVFP4` (40 layers: 30 GDN + 10 full attention, 256
routed experts top-8 + 1 shared, hidden 2048; constants in `TODO.md` section 1
and `ALGORITHM.md` section 0).

## Canonical standing (2026-11-16)

Same box, same model, same clean prompt (`bench/prompt-clean.txt`, 442 tokens),
greedy (temperature=0, top_k=1, top_p=1), captured decode, one process per arm
under `prlimit --as=68719476736`:

| metric | FerrumTorrens | FreeToken 0.2.1 | standing |
|---|---:|---:|---|
| bs=1 decode | **36.6-39.0 tok/s** (mean 37.8; 48-token window, n=8) | 36.3-43.4 tok/s | **~1.0-1.15x behind** |
| -- step span, same 48-token window | 25.6-27.2 ms (CUPTI) | 22.9-23.4 ms (torch.profiler) | **~1.1x** |
| prefill pp, clean 442-token prompt | **335.6 tok/s** (334.5-336.7, n=8) | 366.2 at 476-478 tokens | behind at this length |
| prefill pp, ~517 / ~2057 tokens | 401 / 958 tok/s | 366.2 / 725.0 | **1.10x / 1.32x ahead** |
| K=4 aggregate / serial window | 26.2 / 16.6 tok/s | 25.17 / 11.70 | **1.04x / 1.42x ahead** |

Caveats that make any comparison honest:

- **Decode tg falls as the measured window grows**: the expert-miss rate drifts
  up as the continuation enters new text (R21). Always state the window. At 128
  decoded tokens: ours 30.7-31.6, FT 36.3-38.7 (~1.2x). At 48 tokens both are
  faster; the span row above is the 48-token pair. Report misses/step with every
  decode number: it moves tg ~15% on its own.
- **FT's absolute decode number swings 36.3-47.0 tok/s** across prompt, cache
  warmth and power cap (R14b's 47.0 was 40 W; R16's 43.4 was a tainted prompt).
  Never compare against a stale reference: decision 76's 30.3 tok/s (0.2.0-era)
  is retired.
- Prefill: ours is in-process first-token time; FT's number carries ~0.87 s of
  HTTP per request, so their compute-side prefill (~1086 tok/s marginal) is
  faster than the table suggests and still behind ours at 2057.

## Speculative standing (2026-11-22)

Everything in this section is the spec harness
(`tests/engine_spec_generate.rs::spec_decode_is_token_identical_to_greedy`):
clean prompt, greedy, k=3, 128 output tokens, captured decode and verify, 40 W,
one model-loading process at a time under `prlimit`. Two conventions bind every
number and were not stated in the 2026-11-22 report:

- **The harness tok/s is `128 / full generate wall`, prefill included** (the
  timer wraps `generation::generate`). It is not the canonical windowed tg.
  FreeToken's numbers are its own `predicted_per_second`, the *decode window*
  (first sampled token to last committed token, divided by n-1 steps). Never
  compare the two directly.
- **The harness expert cache is `FERRUM_TEST_SLOTS=384`** (the test default; it
  leaves room for the draft's 433 MiB resident bank), not the canonical 2048.
  384 slots starves the expert cache *and* sits below the 512-slot
  (`2 * num_experts`) prefill-overlap threshold, so prefill silently falls
  back to the chunked LRU path. No 2026-11-22 number is comparable with the
  canonical standing or with the decision 184-187 rows.

### S0 re-pinned standing (2026-11-22, measured)

S0 of Phase S is complete. One process per point under the 64 GiB cap, clean
prompt, greedy, k=3, 128 tokens, MTP FTW, text-only, captured decode, 40 W.

Slot sweep (one rep per point; tok/s is `128 / full generate wall`, prefill in):

| slots | plain | spec | ratio | verify/step | accept/step | prefill+1 | peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 18.4 | 14.9 | 0.810x | 174.9 ms | 2.53 | 1.37 s | 4965 MiB |
| 1024 | 21.8 | 18.0 | 0.826x | 133.3 ms | 2.53 | 1.34 s | 5829 MiB |
| 2048 | 25.3 | 19.9 | 0.787x | 115.6 ms | 2.53 | 1.34 s | 7557 MiB |

All three token-exact. Verify falls along the predicted 175 -> 133 -> 116 ms
curve and prefill pins at ~1.3 s above 512 slots, but **plain decode speeds up
too** (18.4 -> 25.3 tok/s), so the spec ratio never improves monotonically and
no slot count flips the exchange sign. Accept is cache-size independent
(91/108 drafts, per-position [34, 32, 25], 0 margin hits). 2048 loads with
~594 MiB headroom.

**Declared standing: 2048 slots** (canonical config of decisions 184-187; the
2026-11-22 S0 decision). Six interleaved reps, order A,B,B,A,A,B, one process
per rep:

| metric | mean | median | min | max |
|---|---:|---:|---:|---:|
| plain, full-wall tok/s | 25.667 | 25.700 | 25.4 | 25.9 |
| spec, full-wall tok/s | 19.667 | 20.050 | 17.8 | 20.2 |
| spec/plain ratio | 0.766 | 0.779 | 0.695 | 0.788 |
| draft ms/step | 4.12 | 4.07 | 4.00 | 4.47 |
| verify ms/step | 113.93 | 113.79 | 113.14 | 115.03 |
| commit ms/step | 11.33 | 7.69 | 7.31 | 29.56 |

All six token-identical. Rep 5's 29.56 ms commit was a host stall that pulled
its spec number to 17.8; the other five reps sit at 20.0-20.2. Verify is
~93% of phase ms at this standing too.

Matched FreeToken arm (local checkout `14119b8`, 0.2.1, serial expert load,
bf16, graph bs 1, triton attention, same clean prompt/params; their tok/s is
the decode window, ours above is the full generate wall):

| slots | FT plain | FT spec | ratio | accept | note |
|---:|---:|---:|---:|---:|---|
| 1024 | 29.54 | 35.52 | 1.202x | 0.960 | 128/128 token-exact, 1 rep |
| 2048 | 36.66 | -- | -- | -- | spec OOM: the MTP draft's extra 1024 MiB bank will not fit beside a 2048-slot expert cache (859 MiB free of 7.53 GiB) |

The 2048 plain arm needed `--memory-ratio 0.98` (default 0.9) to allocate KV;
the 1024 pair used the default. KV capacity does not bind either workload
(570 tokens used). FT's 2048 plain is ~4% ahead of our ~35 tok/s decode-window
plain (full-wall 25.7 minus ~1.34 s prefill over 128 tokens): plain parity
stands. FT's spec wins at every measured slot count (1.104x at 384, 1.202x at
1024, 1.67x at 1072 in decision 185); its advantage is a larger-cache
phenomenon that this 8 GiB card cannot reach with a draft bank resident. Our
spec loses at every measured slot count. **Never compare our full-wall 0.78x
with FT's 1.202x window directly**; the sign difference is the finding, the
magnitude is not.

S0 pinned the standing and recorded the reference bracket but did not resolve
the spec verdict. S1 (instrument the verify step) is done below and
re-attributed the step; the re-ordered plan is Phase S in "The plan".

### S1: the verify step (2026-11-22, measured)

S1 instrumented the captured verify at the 2048 standing. Spec ran **first**
(`FERRUM_SPEC_REVERSE=1`) so the host-profile window filled with the 36 verify
steps; the 384-slot profile had sampled only the plain phase.

Host clock (16 spec steps, ms/step):

| span | ms/step | calls/step |
|---|---:|---:|
| step | 122.106 (p50 123.561, p90 142.153) | 1 |
| sync | 65.870 | 1 |
| sync_cpu | 65.867 | 1 |
| launch | 43.132 | 1 |
| launch_cpu | 43.130 | 1 |
| d2h_sync | 6.946 | 9 |
| d2h | 0.740 | 10 |
| readback | 0.139 | 1 |
| stage | 0.043 | 1 |
| host (step - sync) | 56.236 | -- |

Decision 187's 66 ms sync + 44 ms launch floor is therefore **still present**
after the argmax change; the plan's guess that it had gone away was wrong.
`sync_cpu` equals `sync` wall time, so the waiting thread is busy, not parked.

CUPTI activity (37 captured verify steps, head-GEMV segmented, 250 ms span
cut): span 114.90 ms, union busy 107.27 ms (**93% of span**), sum 118.39 ms,
overlap 11.12 ms. The GPU is busy almost the whole step, so the 66 ms sync
waits on real device work, not idle.

Top verify kernels (ms/step, calls/step):

| kernel | ms/step | calls/step |
|---|---:|---:|
| `_index_copy_multi_kernel` | 60.469 | 40 |
| `_fp8_gemm_kernel` | 28.779 | 80 |
| `_nvfp4_gemv_kernel` | 8.483 | 80 |
| `_cast_bf16_f32_kernel` | 4.038 | 241 |
| `_paged_attention_decode_splitk_stage1_kernel` | 2.932 | 10 |
| `_gdn_decode_kernel` + `_conv_decode_kernel` | ~0.80 | 160 |

**The verify is copy-bound, not compute/idle-bound**, the opposite of S1's
predicted 2048 branch. `_index_copy_multi_kernel` alone is 40 calls (one per
layer) and 53% of union busy: the 4-row union fetches ~787 MiB/step of experts
(~11.6 misses/layer x 40 at 1.695 MiB and ~13 GB/s), ~5x plain decode's copy.
Capacity (2048 slots), the copy kernel (~13 GB/s, closed) and union dedup are
already at their limits, so S3's capacity-only remedy applies even at 2048;
its "expected compute/idle-bound at 2048" is retired.

**The verify's dense stage is mis-tiled, not per-row (2026-11-22, probe).**
The m=4 projection GEMMs already batch all k+1 rows per call (80
`_fp8_gemm_kernel` calls = 2/layer), but the cubin tile is
`GEMM_BLOCK_M = 128` (`python/ferrum_kernel/fp8_linear.py`), so every call
pads 4 rows into a 128-row MMA tile: 360 us/call against the plain split-K
m=1 pair's ~54 us on identical weight bytes (~1.11 GiB/step of fp8 weight
reads: gdn qkvz [12288, 2048] x30, gdn o [2048, 4096] x30, attn qkv
[5120, 2048] x10, attn o [2048, 4096] x10). A same-source JIT probe
(`scripts/fp8-gemm-small-m.py`, FT venv, 8 weight instances rotated so L2
cannot serve repeats) moves the whole stage 15.36 -> 4.50 ms/step at
BLOCK_M=16 (bm32: 5.05-5.15), with the per-shape winners at the ~255-265
GB/s HBM read roofline, and **every small-M variant bit-exact against the
128 tile** (BLOCK_K unchanged, so per-row K accumulation order does not
move). Projected onto the committed-cubin CUPTI baseline that is **fp8
28.8 -> ~8.4-9.6 ms/step, a ~19-20 ms cut**; the projection is a JIT ratio
times the CUPTI baseline, so the engine change still gates on the Rust-side
cubin A/B. `_nvfp4_gemv` (8.48 ms/step, ~3.7x plain) and the
paged-attention stage1 (2.93 at 10 calls, 3.2x, where the 4 rows share K/V)
are the same mis-tiled class and the follow-on bundle. The K=2..16 batched
decode path pays the same 128-row padding (`fp8_gemv` at m=1, `fp8_gemm`
above), so the small-M cubin serves both -- measured at K=16 in decision 202.

The 43 ms `launch_cpu` is real but overlaps GPU execution (43 + 66 ~= 107 ms
of GPU busy); cutting it alone will not shorten the step. GDN kernels are
only ~0.8 ms of the verify, so S2's device-time ceiling is small: the 7.7 ms
commit phase is mostly launch/host overhead and the refresh draft pass.

### Decision 196 feasibility: verify-expert prefetch overlap (investigated, no mechanism)

The 2026-11-22 lever asks whether the ~4 ms draft phase can prefetch the
verify's expert union so the copy hides behind draft work. Three independent,
already-recorded blockers make this infeasible on this checkpoint; there is no
untried mechanism to implement:

1. **Data dependency (DONE.md 89, R3 withdrawn).** The verify's router ids for
   layer L+1 do not exist until layer L's MoE finishes -- a decoder's MoE is
   the last op of its layer, and the verify's 4 rows share each layer's router
   GEMM. Every layer's union, not just L+1's, depends on hidden states computed
   *inside* the verify graph, which the host never sees (`lru_ensure` rewrites
   expert ids to slots on-device). The draft cannot know the union to fetch.
2. **Window size.** The copy is 60.5 ms of pinned-H2D at the ~13 GB/s bandwidth
   floor (DONE.md 75: ~0.013 s per routed token; 4 rows x ~11.6 misses/layer x
   40 layers). The draft window is ~4 ms. Even with perfect foreknowledge and
   a DMA copy that used no SMs, a 60 ms transfer cannot hide in a 4 ms window.
   The copy is per-token physics, not launch overhead.
3. **Same-layer overlap already tried and neutral (DONE.md 97, reverted).** The
   prefetch/finish split ran the miss copy on a second stream against the same
   layer's shared expert: correct and capture-safe but **neutral**, because
   `index_copy`'s resident CTAs hold every SM slot while PCIe-stalled, so the
   shared expert waits for the copy. The routed copy against the shared expert
   is the only router-independent window (~0.06 ms of work vs ~0.74 ms of
   copy), and it is too small to matter. FreeToken performs no speculative
   expert prefetch either (its `runner.py` overlaps only the D2H drain with
   `post_verify` via an event).

Decision 196 is resolved as a **negative result with no code change**: the
4-row expert union is structural bandwidth on this 8 GiB card. The remaining
levers are the dense-stage retile (the S1 probe above, the only one whose
ceiling crosses break-even) and accept coverage (FT 0.960 vs our 0.843 at
1024 -- 3.88 vs 3.53 tokens/step), which is the S4 top-N probe.

### Timeline since the spec work started

| point | slots | plain tok/s | spec tok/s | ratio | accept/draft | draft/verify/commit ms per step |
|---|---:|---:|---:|---:|---:|---|
| M9.6/M9.7, first device loop (R14; short-prompt gate, pre-canonical protocol) | harness default | 18.1 | 12.2 | 0.68x | 0.50 | verify row 39.4 ms vs 48.7 plain |
| decision 184, captured verify (4 balanced reps) | 2048 | 25.0 | 14.7 | 0.59x | 0.37 | 4.3-4.6 / ~105 / ~6.8 |
| decision 186, full-history draft KV (1 rep) | 2048 | 22.8 | 19.8 | 0.87x | 0.92 | 4.9 / 115 / 14.9 |
| decision 187, batched device reads (2 reps) | 2048 | 23.3-25.3 | 21.4-21.5 | 0.85-0.92x | 0.92 | ~4.0 / ~115 / ~10 |
| `3ac68c3` A/B, MTP FTW (6 interleaved reps) | 384 | 15.87 | 13.40 | 0.845x | 0.876 | 3.84 / 175.1 / 8.79 |
| S0 re-pinned standing (6 interleaved reps) | 2048 | 25.7 | 20.05 | 0.779x | 0.843 | 4.12 / 113.9 / 7.69 |

All rows are token-exact against plain greedy. The 2026-11-21 trims and probes
(trust-scan short-circuit, batched draft-head argmax, verify accumulate,
device hidden relay, four-row shared expert) measured flat or were reverted;
they are recorded under Closed levers. FreeToken's recorded spec points:
1.06x same-cache HTTP (decision 152), 1.67x offline API at 1072 slots (decision
185), 1.104x at 384 slots (2026-11-22, below).

### The 2026-11-22 A/B: device argmax + one-sync readback is flat

Six interleaved one-process-per-rep arms (A candidate `3ac68c3`, B base
`98422ba`, same MTP FTW `.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw`, no
profilers): spec **13.40 vs 13.40 tok/s** mean and median, verify 6144.3 vs
6183.0 ms, plain 15.87 vs 15.80. All arms token-identical (35 steps, 92/105
drafts accepted, per-position [34, 32, 26], 0 margin hits).

The change (device `argmax_last_f32` cubin, one stream sync, hidden readback
reusing it) removes the full `[k+1, vocab]` logit D2H from the captured verify
path and is a **structural cleanup, not a speed win**: at this standing the
verify step is not readback-bound.

Phase split (candidate mean over 35 steps): draft 3.84, verify 175.09, commit
8.79 ms/step; **verify is 93.3% of phase ms**. The 9.55 s spec wall decomposes
as ~6.57 s decode phases + ~2.9 s prefill (target 2598 ms at 170 tok/s + the
draft's hidden-only prompt pass) + glue. Plain decode in the same process:
7.99 s wall, so ~42.4 ms/step decode-only; the `FT_PROFILE_HOST` window sampled
the plain phase and corroborates it (step 40.0 ms, sync 38.3).

**Host-profile coverage caveat:** that host profile did not sample a single
spec step. The plain arm runs first and its 128 steps filled the SKIP=2/STEPS=8
window, so the report's "captured decode/verify host overhead is small"
reading is unsupported for verify; the 40 ms step matches plain decode-only,
not the 187.7 ms spec step. Decision 187's 2048-slot profile (sync 63.6 ms +
launch 43.9 ms, both burning thread CPU, + ~7 ms other host work of a
122.8-127 ms step) remains the only verify-step host profile, and it predates
both the slot change and the argmax change.

### FreeToken at the matched nominal config (single rep, 2026-11-22)

Local checkout `.model-cache/bench/FreeToken` (`14119b8`), driven by
`scripts/freetoken_probe/spec_qualify.py`: 384 expert slots
(`moe_cache_size=384`, auto off; verified in their source to be expert
slots), serial expert load, bf16, graph bs 1, triton attention, clean prompt,
greedy, 128 tokens, k=3, 96 GiB address cap: plain **23.40 tok/s**, spec
**25.84 tok/s**, **1.104x**, accept 95/99 (**0.960**), 128/128 token ids
exact (the same ids our runs emit).

Derived decode-only, since their tok/s is the decode window: FT plain
**42.7 ms/step**, spec **148.9 ms/step** over 33 steps. Like-for-like against
us at the same nominal slots:

| comparison (384 slots) | FerrumTorrens | FreeToken | standing |
|---|---:|---:|---|
| plain, decode-window | ~42.4 ms/step (~23.7 tok/s) | ~42.7 ms/step (23.40) | parity in this single rep; unattributed |
| spec step, decode-window | 187.7 ms/step (19.5 tok/s) | ~148.9 ms/step (25.84) | **~1.26x behind** |
| spec ratio | 0.845x (full-wall) | 1.104x (window) | loss vs win |
| full-wall spec | 13.40 tok/s (9.55 s) | 19.4 tok/s (6.61 s) | 1.45x behind |

The bench report's bottom line ("FT spec 25.84 vs ours 13.40, 1.93x") mixed
the two windows and overstates the gap; the honest like-for-like spec gap at
matched nominal slots is ~1.26-1.45x, and **FT's whole spec step costs less
than our verify phase alone** (148.9 vs 175.1 ms/step). FT's own ratio is
cache-size dependent (1.67x at 1072 slots, 1.104x at 384): speculation pays
when the verify union working set fits, for them and for us.

### The exchange arithmetic

Break-even: the spec step must cost less than `plain_step x tokens_per_step`.

| standing | plain step | spec step | tokens/step | ms/token | break-even step | verdict |
|---|---:|---:|---:|---:|---:|---|
| ours, 2048 slots (decisions 186/187) | ~29.5 | ~129 | 3.76 | 34.4 | ~111 | +18 ms over |
| ours, 2048 slots (S0, 6 reps) | ~28.4 | ~125.7 | 3.53 | 35.6 | ~100 | +25 ms over |
| ours, 384 slots (2026-11-22) | ~42.4 | ~188 | 3.66 | 51.3 | ~155 | +33 ms over |
| FreeToken, 384 slots (1 rep, derived) | ~42.7 | ~148.9 | 3.88 | 38.4 | ~166 | 17 ms under |

The verify's MoE fetch is already deduped across the k+1 rows (`lru_ensure`
dedups first occurrences inside one CTA, then one `copy_missing` per layer),
so at a starved cache the copy scales with the union working set (40 layers x
16-24 unique experts per verify step) and no policy dodges it (decision 162):
the lever is capacity, not the kernel (Phase 1 closed at ~13 GB/s) and not
admission.

### Gaps and regressions since the spec work started

- **Fixed**: accept rate (0.37 -> 0.876/draft against FT's 0.960, decision
  186's full-history draft KV); host readback (per-row syncs -> batched ->
  device argmax + one sync, decisions 187/`3ac68c3`); draft cost (4.3-4.6 ->
  3.84 ms/step); commit cost (14.9 -> 8.79 ms/step at near-equal accept, 2.76
  vs 2.63 drafts/step).
- **Moved against us, and it dominates**: the standing point. 2048 -> 384
  slots (the MTP-FTW harness default leaves room for the 433 MiB draft bank)
  pushed plain decode-only 29 -> 42.4 ms/step, verify 115 -> 175.1 ms/step,
  and target prefill 1.3 -> 2.6 s (chunked-LRU fallback below the 512-slot
  overlap threshold). Every 2026-11-22 number is dominated by this. **Retired
  by S0 (decision 195):** the standing is back at 2048 and the 384-slot row is
  now historical; use the "S0 re-pinned standing" table for current numbers.
- **Not a regression**: the engine. The candidate-vs-base A/B is flat on both
  arms, and every change since decision 187 is token-identical structural
  cleanup with no measured wall cost.
- **Delivered by S1** (was: missing at the current standing): the verify-step
  host profile, the CUPTI trace and the miss count (~11.6 misses/layer x 40)
  are in the S1 section above; the ~114 ms verify splits as copy 60.5 +
  non-copy compute ~44 + ~7 idle, the host floor hidden under 107 ms of busy.

### What separates our spec step from FreeToken's (source-verified, both sides)

1. **The verify step** (93% of our phase ms). FT's whole step at the same
   nominal slots is ~148.9 vs our verify's 175.1 ms/step. Our verify inherits
   the plain-decode per-row profile four times over: per-miss copy ~143 vs
   ~127 us, the decision-151 per-row router mandate (40 extra GEMMs; required
   for exact routing on this checkpoint family), and a ~1000-node verify
   graph against FT's ~800-node step. The dense half of that "four times
   over" is measured as 128-row tile padding at m=4, not per-row cost (the S1
   probe); the copy half is the structural bandwidth of Decision 196.
2. **Commit**: `commit_verify` replays each accepted row through
   `conv_decode` + `gdn.decode` per GDN layer (~2 x 30 x 2.63 = ~160
   launches/step), and the commit phase also carries the draft refresh pass.
   FT advances the accepted prefix with one fused `gdn_state_replay` per layer
   and overlaps its post-verify draft pass with the readback event.
3. **Relay residency**: ours is `Vec<f32>` host slices uploaded/downloaded per
   chain call, one device sync each; FT's `HiddenRelay` never leaves the
   device.
4. **Chain capture**: FT's `ChainGraphs` replays the k-1 chain steps as one
   graph per batch size; ours is host-driven. Small (draft is 3.84 ms/step).
5. **Accept**: 0.876 vs 0.960 per draft; ours is conditional 0.971 / 0.941 /
   0.812 by position, so the third draft is the residual. Six percent fewer
   tokens/step: second-order now, no longer the explanation it was at decision
   184.
6. **Prefill at the starved standing**: 2.6 s vs ~1.6 s for FT's plain arm
   (both engines lost their overlap threshold; our chunked path loses more).

## The bs=1 decode gap, decomposed (R24/decision 169, span accounting corrected 2026-11-16)

Per step, device side, same prompt/conditions (FT: torch.profiler, 16 steps;
ours: CUPTI activity trace, 52 steps). `union` is the GPU-busy time; `sum` counts
the two streams separately:

| component | FerrumTorrens | FreeToken | delta |
|---|---:|---:|---:|
| expert miss copy (serialized with the rest; shared expert hides under it) | 12.4-14.6 ms (~102 misses x 143 us) | 12.37 ms (~98 x 127 us) | 0.0-2.2 |
| compute excluding the copy and the starved shared expert | 10.7 ms | 10.3 ms | +0.4 (parity) |
| -- heavy GEMVs (FP8 projections, routed, head) | 7.45 | 7.89 | -0.4 (ahead) |
| -- everything else (norms, router, attn, conv, glue) | 3.2 | 2.4 | +0.8 |
| shared-expert pair (starved, and inside the copy window) | 12.0 busy | -- | 0 span |
| inter-node idle (2069 vs ~800 nodes) | **4.1 ms** | ~0.2 ms | **+3.9** |
| step span | 27.5-29.4 ms | 22.9-23.4 ms | **+5 +/- 1** |

The tail, stage by stage (ms/step; FT column from its per-kernel table). Read
the "ours" column as device-busy: these are 1-2 us kernels and their *stage*
cost is a fraction of the dispatch gaps they add, which is why the idle row
above is the lever and this table is not:

| stage | ours | FT | note |
|---|---:|---:|---|
| `ensure_experts` / `_lru_ensure_kernel` | 0.36 (**landed**; was 1.66 in the A/B arm) | 0.19 | in-register argmin per miss, 2026-11-16 |
| shared expert (solo) | 0.33 | ~0.4 | 16 CTAs is fine; 12.0 ms busy under the copy is starvation, not cost |
| norms (~110 nodes) | ~1.2-2 | 0.095 | the GDN tail is fused now; q/k and the final norm still compose |
| paged attention | 0.92 | ~0.2 | re-reads K/V per q head; FT's staged kernel shares tiles |
| router (gate + topk) | 0.74 | 0.18 | f32 matmul + op chain vs one fused kernel |
| conv + recurrence | 0.89 | 0.39 | recurrence at parity; the conv is ~10x FT's per call |
| routed GEMV | 2.3 | 1.55 | both marlin-style; our tile never swept against theirs |
| graph-node dispatch | **4.1 idle** | ~0.2 | 2069 kernels/step vs ~800 |

**Root cause: node count, not launch geometry.** Our non-copy compute is 10.7
ms against FT's 10.3, our heavy kernels are ahead, and 1297 of our 2069 nodes
are elementwise glue that take 1-2 us each. What we pay is ~1.4 us of dead time
per node: 4.11 ms of union idle, 2.85 ms of it in sub-5-us gaps. Fewer, larger
kernels is the lever; retuning a 1-CTA kernel that costs 1.5 us cannot pay for
its own A/B. This also explains the S8/R9.2 "fusion regresses" results
differently than the review assumed: those fusions did cut nodes, but they also
moved work into slow kernels, so the two effects cancelled.

Busy-vs-span caution, corrected twice on 2026-11-16: the "43.4 ms device-busy"
figure in R24 was a **sum across streams**, not work. The union (GPU-busy) time
is ~23.4 ms/step, within 1 ms of FreeToken's 22.5, and the step decomposes
cleanly as

    span = copy (12.6) + non-shared compute (10.7) + inter-node idle (4.1)

with the shared expert's 12.0 ms of device-busy **entirely inside the copy
window**. Both facts are measured, not inferred:

- Solo, `shared_expert_nvfp4_phase1` is **8.1 us/call** (0.33 ms/step for 40
  launches). Under the copy it stretches to 270-535 us/call -- 30x -- because
  the copy's 384 CTAs x 4 warps (1536 warps) fill every warp slot on 26 SMs, so
  the shared expert's 64 warps are throttled to the copy's pace. Bench: 40
  phase1 launches take 0.48 ms alone, 0.74/1.98/9.63 ms with 1/4/40 copies in
  flight.
- That starvation is *span-free*: the copy does not overlap the layer's real
  compute (sum 36.7 - union 23.4 = 12.4 ms, exactly the shared expert's
  starved busy), it overlaps the shared expert instead, and the layer waits
  for the copy anyway. R18 (duplicating the fused pair costs nothing) and R22
  (a 384 -> 48 CTA copy grid changes the mechanism and not the step) measured
  the same thing end to end.

So: compare spans between engines, use per-kernel busy only for the same kernel
before/after, and never size a lever from a starved kernel's busy time.
Tooling: `scripts/cupti-trace/step-budget.py` (span, union busy, overlap,
per-kernel table).

Attribution caveat: FT's `_nvfp4_gemv_splitk_kernel` (80 calls, 0.395 ms) is
assigned above to the shared expert (40 layers x gate_up + down). If it is
routed work instead, the routed gap grows to +48% and the shared-expert gap
shrinks; verify against the FT source before sizing those two items.

**Cache-starvation sensitivity (new 2026-11-22, open attribution).** The
decomposition above is a 2048-slot fact. At 384 slots our plain decode-only
step is ~42.4 ms and the single-rep FT arm's decode window is ~42.7 ms:
nominal parity, a *better* relative standing than the ~1.1-1.2x span gap at
2048 slots. One rep, unknown miss counts on either side, so claim nothing
yet. What is known: both engines degrade steeply as the cache shrinks (ours
29 -> 42 ms/step from 2048 -> 384 slots; FT 23 -> 43), and the fixed per-miss
gap (143 vs 127 us) rides on top. Settle it with one CUPTI trace plus miss
counts per engine at 384 slots before treating small-cache behavior as a
lever; if a sub-512-slot config is ever a supported serving point, the
chunked-prefill fallback (2.6 s vs ~1.6 s for FT at 442 tokens) is the larger
small-cache defect.

## The plan

### Phase 0 -- measurement first (prerequisite)

- Re-baseline the canonical standing whenever the engine, the reference or the
  prompt changes; retire stale numbers immediately.
- **Sub-5% levers are decided on CUPTI device-busy per kernel**, not wall tg
  (~+/-5% run noise). Wall tg only gates a landed bundle (n>=8, order-balanced).
- Report misses/step with every decode tg number (workload swings tg ~15%).
  A/B arms must decode the same token trajectory (teacher-forced ids or a
  matched-miss control): greedy arms diverge at token 2 and then measure
  different workloads (decisions 164/165).
- **Spec A/Bs additionally pin and report**: the FTW (MTP vs overlay), the
  slot count, KV dtype/pool, the tok/s window convention (full wall vs decode
  window), accept per position, and misses/step. Never compare our full-wall
  tok/s against FreeToken's decode-window `predicted_per_second`, and never
  call a host profile a spec profile without checking which phase its sampled
  steps landed in (the 2026-11-22 window filled during the plain arm).
- Instruments: `FT_PROFILE=1` (eager stages), `FT_PROFILE_HOST=1` (host spans;
  set SKIP past the plain phase for spec steps), `FERRUM_SPEC_PROFILE=1`
  (draft/verify/commit), `FT_LOGIT_TRACE=1`, `FT_MISS_TRACE=1`,
  `FT_ROUTE_TRACE=<path>` + `scripts/route-trace-sim.py`,
  `FERRUM_DUP=<groups>`, `scripts/cupti-trace/` (captured-step per-kernel
  device busy; the only tool that sees the captured step, including the
  captured verify), `scripts/freetoken_probe/`.

### Phase 1 -- the miss copy (link-bound; <=1 ms left at 2048)

**Re-measured 2026-11-16 (decision 172): this phase is nearly closed.** The
"14.6 vs 12.37 ms" gap in the R24 table was a window with more misses, not a
kernel defect: at the current miss rate our copy is 12.4-12.6 ms/step, the same
as FreeToken's. Per miss we are at ~143 us (13.0 GB/s) against their ~127
(14.0) and a pinned-H2D ceiling of 14.4.

A captured 39-layer microbench (`/tmp` bench, decision 172) swept what the
review blamed and what this plan proposed:

| variant | us/miss | GB/s |
|---|---:|---:|
| current (4-byte elements, 384 CTAs) | 137.8 | 12.9 |
| 8-byte elements, same grid | 137.0 | 13.0 |
| 16-byte accesses (`v4.b32` via arg specialization), per-bank grids | 137.4 | 12.9 |
| segment 16K/32K/64K/128K/256K per CTA, 4-16 warps | 136-139 | 12.7-13.0 |
| load `.cg` vs `.cv` vs none, store `.cs` vs default, evict-first | 136-143 | 12.4-13.0 |

Everything lands within noise at ~13 GB/s. Request width, cache hints, grid
shape and per-CTA work are all innocent: the copy is at 90% of the pinned link
and FreeToken is at 97%. **Do not restructure the kernel for this.** The ~1 ms
that remains is link efficiency (FT's 16-byte streaming pair, `.wt` stores) and
is worth one attempt only if bundled with something else.

Consequence for the plan: the copy is ~45% of the step and both engines pay it.
Anything the copy currently hides is free *in span* (see the shared expert
below), and the way to stop paying it at all is Phase 3 (batching dedups the
misses), not a faster copy. **2026-11-22 amendment:** at a starved sub-512-slot
cache the copy's wall share grows (plain ~28.6 of 42.4 ms/step in the eager MoE
stage; the dominant share of the 175 ms verify), so *if* a small-cache standing
ever becomes a supported serving point, the streaming-store attempt earns its
one try; at the canonical 2048-slot standing it stays closed.

### Phase 2 -- the tail: node count, not launch geometry (~4 ms of idle)

**Re-scoped 2026-11-16 (decision 172).** Our non-copy compute is **at parity
with FreeToken** (10.7 vs 10.3 ms). What we pay is ~1.4 us of dead time per
node across ~1300 nodes. The fix is **fewer kernels**, and ten cuts have
landed it: materialize nothing that is already a contiguous run (-190,
decision 173), replace a 12-node chain with the fused cubin that already
exists (-360, decision 174), widen constant weights once (-50, decision 175),
give the q/k norms their own row-per-program cubin (-180, decision 176), do the
GDN router in one bf16 GEMM (-60, decision 188), address both GDN state paths
by device slot inside their kernels (-60 each, decisions 189/190), fuse the MoE
staging copies and the q/gate de-interleave into their following ops (-60,
decision 191), fold the routed result copy into the shared-expert add (-40,
decision 192), and read the MoE router gate/activation as bf16 straight into
f32 logits (-40, decision 193). The last six cut nodes but their wall effect is
inside the run-to-run noise; do not count any of them as a measured speed win.
Fuse the glue that remains; do not retune 1-CTA tiles:

| item | status | measured |
|---|---|---|
| `ensure_experts` per-miss argmin | **landed** (decision 171) | 1.66 -> 0.36 ms/step, span -1.8 ms, tg +7.4% |
| row-major views are views, not copies | **landed** (decision 173) | 2069 -> 1879 nodes, union idle 4.11 -> 3.84 ms, ids bit-identical |
| the GDN output tail as one `rmsnorm_gated` row per value head | **landed** (decision 174) | 1879 -> 1519 nodes, union idle 3.68 -> 2.95 ms, span -1.0 ms, tg 36.9 -> 38.0 (+2.8%) |
| q/k norm fusion (hidden 256) | **landed** (decision 176) | 1469 -> 1289 nodes, union idle 3.43 -> 2.65 ms, span -1.75 ms, tg 36.6 -> 37.5 (+2.5%) |
| constant weight casts | **landed** (decision 175) | `_cast_bf16_f32` 140 -> 90/step, ids bit-identical, below span noise |
| GDN router as one bf16 GEMM | **landed** (decision 188) | 1289.5 -> 1229.5 nodes/step, 3-round A/B identical ids and span win 3/3 |
| recurrent state addressed by device slot in GDN decode | **landed** (decision 189) | 1229.5 -> 1169.5 nodes/step, span 29.37 -> 28.82 (3/3), tg 33.8 -> 34.5 (3/3) |
| conv state addressed by device slot in GDN conv | **landed** (decision 190) | 1169.5 -> 1109.5 nodes/step, -0.14 ms real device busy, span/tg inside noise |
| MoE staging copies + q/gate de-interleave fused | **landed** (decision 191) | 1109.5 -> 1049.5 nodes/step, union busy -0.10 ms, span inside noise |
| routed result copy folded into the shared-expert add | **landed** (decision 192) | 1049.5 -> 1009.5 nodes/step, union busy -0.02 ms, span inside noise |
| MoE router GEMM reads bf16 operands into f32 logits | **landed** (decision 193) | 1009.5 -> 969.5 nodes/step, union busy -0.20 ms, span inside noise |
| remaining glue (5 `_copy_strided`, ~100 `_cast_bf16_f32`, `_unary`, `_scalar`, `_col_mul`, `_binary`, `_cast_f32_bf16`, `_sum_last`) | open, biggest | ~200 nodes/step |
| GDN block (81 `_gather_rows`, 81 `_add_rmsnorm`, 80 `_scatter_rows`, 40 conv) | open | ~420 nodes/step; R9.2's fused norms regressed as a *fused 1-CTA* kernel, revisit as a node-count change |
| split-K / shared-expert geometry | **closed as no-win** | the phase1 body is 8.1 us/call solo; its 270 us is throttling behind the copy and it costs no span (R18/R22 agree) |
| decode attention GQA tiles, router fusion, conv geometry, routed-GEMV tile | open, small | each 0.3-0.9 ms of *busy*, and busy is not what we are short of: fold them into the same bundle only if they remove nodes |

Expected span after Phase 2: copy 12.6 + compute 10.7 + ~0.5 idle = **~24 ms**,
i.e. **a tie with FreeToken's 22.9-23.4**, not a win. Getting *ahead* needs one
of: the copy overlapped with compute instead of serialized behind it (the 12.4
ms overlap in the trace is the shared expert, not real work, and R22 showed a
smaller copy grid does not buy it), fewer misses (Phase 3 batching), or compute
below FT's. Phase 3 is where the durable win is.

Bundling rule stays: these are sub-5% items each, so gate the bundle on CUPTI
(union idle + kernel count) and a wall-tg A/B (n>=8, matched trajectory).

### Phase 3 -- the structural truth

bs=1 decode ends at parity, not a win: the copy is ~50% of the step at the PCIe
link limit and both engines pay it, misses are workload physics (Belady bound
-17.5% for ANY policy), and capacity is VRAM-capped (~2292 slots; `BLOCK_C` is
a power-of-two sort bound, 4096 slots = 7.1 GiB does not fit). The durable win
is serving: batching amortizes the weight reads AND the copy (misses dedup
across the batch in the flat expert-id space), and the engine already leads
there (K=4: 1.04x aggregate, 1.42x serial). Push K higher and make continuous
batching the headline metric.

**K sweep, measured 2026-11-16 (decision 177).** `dispatcher_batching` sweeps
K (`FERRUM_BATCH_K`) and the graph arm (`FERRUM_BATCH_GRAPH=1`):

| K | serial arm | batched, eager | batched, captured | capture gain |
|---:|---:|---:|---:|---:|
| 4 | 32.4-33.0 | 53.5 | 57.0 | +6.5% |
| 8 | 35.7-36.6 | 56.4 | 83.3 | +48% |
| 16 | 30.4-32.6 | 54.0 | **99.2** | +84% |
| 32 | 15.1-16.1 | 15.5 | 64.7 | +4.2x (both collapse) |

Two findings. (1) **Capturing the batched step is the Phase 3 lever, not K
itself**: the eager curve plateaus at ~55 tok/s while the captured curve keeps
climbing to 99. The engine already captures per batch size, so this is a
config/admission question. (2) **K=16 is the measured optimum; K=32 collapses**
and drags its own serial arm down with it, i.e. the cliff is expert-cache
working set, not the batch. Absolute numbers here are not comparable with the
clean-prompt K=4 row above (different prompt, window and harness).

**Serving point landed (decision 182).** Default `max_running_requests` is 16
in both the Rust config and `nix/module.nix`, KV pool default 16384 tokens, K=32
stays off because of its expert-cache cliff. `tests/dispatcher_batching.rs`
pins it with a K=16 captured-vs-eager token equality gate and a default-config
load-and-batch gate.

### Phase S -- speculative decode (ordered; new 2026-11-22)

S0. **Re-pin the standing -- DONE (2026-11-22, decision 195).** Full numbers
    and the two-window caveat are in "S0 re-pinned standing" above; the 2048
    standing and the FT@1024 bracket are recorded there. The exchange did not
    flip sign.
    Result: verify 175 -> 133 -> 116 ms/step and prefill pinned ~1.3 s above
    512 slots, but plain sped up too, so the ratio never improved monotonically.
    Declared 2048; 6-rep A/B plain 25.7 / spec 20.05 full-wall, verify 113.9
    ms/step, accept 2.53/step. FT spec cannot load at 2048 (the extra 1 GiB
    draft bank OOMs beside a 2048-slot expert cache); its 1024 pair is 1.202x
    at accept 0.960.

S1. **Instrument the verify step -- DONE (2026-11-22).** Full host/CUPTI split
   is in "S1: the verify step" above. The verify is 93% GPU-busy and copy-bound
   (60.5 ms/step expert union fetch), decision 187's 66+43 ms host floor is
   still present, and S3's predicted compute/idle-bound branch is retired.
   Original task: CUPTI the captured verify step (span,
   union busy, per-kernel, miss counts) and capture a real verify-step host
   profile (SKIP past the 128 plain steps). Deliverables: the
   copy/compute/idle/launch split of the standing's verify ms, and whether
   decision 187's 64 ms sync + 44 ms `cuGraphLaunch` CPU floor still exists
   after the argmax change (the 2026-11-22 plain-phase profile shows launch
   back at ~1 ms, so it may already be gone).
S2. **Fuse the GDN commit replay and cut the refresh head -- DONE
   (2026-11-22, decision 198).** `commit_verify` replayed one
   `conv_decode` + one `gdn.decode` per GDN layer *per row*, and then ran a
   refresh draft over the committed rows. Phase timers split the 7.69 ms/step
   commit into ~1.9-3.7 ms/step GDN replay and ~6.9-8.3 ms/step refresh.
   (a) The verify now stashes post-conv `k`/`v`/`ba` per row and one
   `gdn_replay` cubin advances one live slot over the whole accepted prefix
   (one launch/layer). It is bit-exact against a row-by-row decode.
   (b) A second stream had nothing independent to hide: the replay is only
   ~0.2-0.3 ms/step and the refresh is real forward work. The refresh instead
   prices the LM head once, on its last row -- the only row whose prediction
   the caller consumes. The six-rep token-exact A/B cut commit 378 -> 108 ms
   over 36 steps (10.50 -> 3.00 ms/step) and spec 18.4 -> 20.6 tok/s at a
   flat ~25.5 plain. Still a gap-shrinker: verify is ~113 ms/step, so the
   sign does not flip. Gates: bit-exact device test, interpreter selftest,
   `check-kernels.sh`, `nix build .#kernels`, and the interleaved n>=6 A/B
   with commit sub-phase timers.
S3. **Small-M tiles for the verify's dense stage -- DONE (2026-11-22,
   decisions 199-200).** The S1 probe attributes the
   verify's biggest non-copy block to `GEMM_BLOCK_M = 128` padding at m=4
   and projects fp8 28.8 -> ~8.4-9.6 ms/step bit-exact. Land a small-M cubin
   variant dispatched on `2 <= m <= 8` (`fp8_gemv` keeps m=1, the 128 tile
   keeps prefill chunks), then the follow-ons in the same bundle: the
   grouped `_nvfp4_gemv` and the paged-attention stage1 at m=4. This is the
   only Phase S lever whose ceiling crosses break-even, and the same cubin
   de-pads the K=2..16 batched decode path (the K=16 serving win was later
   measured at +23.6%, decision 202). Gates, in order: the probe (done,
   `scripts/fp8-gemm-small-m.py`), a bit-exact device test per stage, then a
   token-exact interleaved A/B (n>=6) with phase timers plus a CUPTI verify
   trace; re-check the AOT divisibility-attrs question (the toolchain fact)
   because the probe's ratio is a JIT lowering. Verify-graph node count and
   the sync/launch floor are demonstrably not the critical path (93%
   GPU-busy; the launch CPU time overlaps GPU work). Do not re-chase:
   readback (exhausted), the four-row shared expert (no-go), device hidden
   relay (no-win), per-row hidden D2H (readback exhausted), prefetch overlap
   (Decision 196).
   **Measured (2026-11-22):** the fp8 cubin (decision 199) cut verify 113.75 ->
   95.03 ms/step and spec 20.5 -> 23.1 tok/s. The attention follow-on (decision
   200) adds `paged_attention_splitk_stage1{,_bf16}_small_m` with `BLOCK_N =
   32` for `2 <= rows <= 16` (the cap was extended in decision 203); an
   offline order-balanced probe measured 36.8 us
   at 32 against 91.2 us at 128 (m=4, 16 heads), and a 6-rep token-exact A/B
   with `FERRUM_FP8_SMALL_M=1` in both arms moved verify 96.24 -> 94.44
   ms/step and spec 22.9 -> 23.13 tok/s at flat 25.5 plain (0.898x ->
   0.905x). Paired CUPTI shows stage1 2.811 -> 1.199 ms/step at a fixed 10
   calls/step, union busy 90.28 -> 89.22 and span 108.81 -> 107.67 ms, with
   every other top kernel flat. The partial softmax is not bit-identical (2
   of 16384 bf16 outputs differ by one ULP at 4 rows); the device gate and
   six token-exact reps cover that. The grouped `_nvfp4_gemv` tile sweep
   (8/16/32 BLOCK_N x 32/64/128 BLOCK_KW x 2/4 warps on both routed shapes)
   found no reliable win over the shipped 8/64/2 and shipped nothing: it is
   already best on `routed_down` and within the sweep noise on
   `routed_gate_up`, and faster-looking variants change the reduction order.
   The K=16 batched decode number landed later: +23.6% aggregate tok/s at
   the serving default (decision 202), token-identical in six interleaved
   reps. The attention stage1 cap was probed at m=16 and extended to 16 in
   decision 203: a further +1.6% on the same K=16 serving batch.
S4. **Accept polish -- probe DONE, beam closed (2026-11-22).** At the 2048
   standing the per-position accept is 0.944 / 0.941 / 0.781 ([34, 32, 25]
   of 36 steps; the 0.971 / 0.941 / 0.812 figures were the 384-slot run)
   against FT's 0.960 aggregate; the third position is the residual. The
   `FERRUM_SPEC_TOPN=1` probe records the draft's top-1/2/3 against the
   target argmax. Raw over 36 steps: position 1 34/35/35, position 2
   33/36/36, position 3 27/30/30; prefix-conditioned (earlier drafts all
   accepted) over 36/34/32 steps: position 1 34/35/35, position 2
   32/34/34, position 3 25/28/28. Top-3 adds nothing at the weak position
   and top-2 is only 28/32 = 0.875 there, below the pre-registered "near
   1.0" gate, so the beam build stays closed. At the current wall +0.1
   accept/step is worth ~0.9-1.1 ms/token (~2.8%), not the earlier ~1.4
   (~3%) estimate. Logs: `/tmp/opencode/s4-ab/coverage/`.
S5. **Draft chain capture (structural).** A `ChainGraphs` port removes the
   last host-driven per-row syncs; draft is 3.84 ms/step, so keep it a
   structure change, never a speed claim.
S6. **Seed-only draft prefill -- DONE (2026-11-22, decision 205).** The
   hidden-only draft prompt pass used to run the whole draft decoder layer and
   return a hidden the first speculative step discards. It now stops after the
   qkv projection and stores K/V directly (`FERRUM_SPEC_SEED_ONLY=0` keeps the
   full layer for A/B). The timer drop is real (440 -> 2 ms), but the sync
   moves into the first spec steps, so the wall win is much smaller than the
   old 5.534 -> ~5.09 s derivation: 5.52 -> 5.40 s median, spec 23.2 ->
   23.65 tok/s (+2.2%, 6/6, token-exact in all 12 reps). The spec ratio moves
   0.905x -> 0.924x and stays below plain 25.6; decision 201's park stands.
   The paired 128-token profile shows the accounting: draft 148 -> 373 ms,
   commit 143 -> 255 ms, verify 3393 -> 3317 ms over 36 steps. Full numbers
   in `DONE.md` decision 205 and "S6: seed-only draft prefill" below. It moves
   full-wall tok/s, not the decode-window rate.
S7. **Three verify rows (k=2) -- DONE (2026-11-22, decision 206).** The
    expert union is copied over `k+1` rows, so `num_steps` 3 -> 2 removes a
    row from every layer's copy. Two mirrored six-rep A/Bs on top of S6 moved
    spec 23.85 -> 24.45 tok/s median (5.37 -> 5.235 s, 12/12 paired wins,
    token-identical in all 24 reps). Accept fell 2.53 -> 1.89/step (36 -> 44
    steps), but verify 93.3 -> 73.3 ms/step and draft 10.4 -> 5.45 more than
    paid for the extra steps. Plain stayed ~25.6, so the ratio is 0.955x and
    spec remains parked. `default_spec_num_steps` is now 2; full numbers in
    "S7: k=2 / three verify rows" below.
S8. **Prefill hit-D2D -- investigated, reverted (2026-11-22, decision 207).**
    The item-8 premise (~20% resident routes at 2048 slots) describes decode,
    not prefill: both gate engines start cold after capture's reset, so all
    10240 prefill rows are misses. A token-exact prototype kept resident rows
    in their LRU slots and staged only misses, but index_copy cost 1778 ms of
    prefill against the whole-layer stream's 1281 ms and batched DMA 1284 ms;
    one 128-token wall was 5.29 vs 5.235 s. Reverted, no flag kept.
S9. **Shared draft/target slot pool -- closed, no refactor (2026-11-22,
    decision 208).** The router-gate half of item 9 had already landed in
    decision 193. The pool would save the draft's 433 MiB only by taking 256
    slots from the target (2048 -> 1792): a mirrored six-rep token-exact A/B
    measured 5.39 s / 23.75 tok/s at 1792 against 5.235 s / 24.45 at 2048,
    with verify 3363-3380 vs 3218-3234 ms over 44 steps. A shared NVFP4-width
    bank cannot hold the fp16 draft either, so no combination remains.
S10. **fp16 draft / 1024 slots -- closed at the capacity control
    (2026-11-22, decision 209).** The required NVFP4/1024 control lost 6.18 s /
    20.71 tok/s against 5.235 s / 24.45 at 2048, token-exact in all 12 reps.
    k=2's accept ceiling is 2/step and 83/44 is already 94.5% of it, so a
    precision gain removes at most one step while the capacity loss costs
    ~0.95 s. The fp16 bank was never built.

**Break-even arithmetic, pre-registered (2026-11-22).** Budget = plain step x
tokens/step = 28.4 x 3.53 ~= 100.3 ms/step; the verify alone was 113.8, so
even a zero-cost draft and commit lost at the current accept (0.88x
ceiling) and still lost at FT-parity accept, budget 110.2 (0.97x ceiling).
At the k=3 standing nothing outside the verify could flip the sign: S2
(commit 10.50 -> 3.00 measured) and S5 (draft) are gap-shrinkers only. S3's
fp8 retile measured -18.72 ms/step and its attention follow-on -1.80, so the
verify budget is met (113.75 -> 94.44 ms/step), but the *full* spec step still
costs more than `plain x tokens/step` because host overhead sits outside the
phase timers: the full S3 bundle moved spec 20.5 -> 23.13 tok/s against plain
~25.5 (0.804x -> 0.905x). The grouped gemv follow-on found no win and S4's
coverage gate failed. S6 then cut the one-off draft prefill and S7 showed the
verify's **row count** is itself a lever: k=2 (3 rows) moved spec to 24.45
tok/s (0.955x) without touching the kernels. No measured lever has flipped
the sign at this prompt length. Judge the stop condition against the
full-wall token rate, not just the verify budget.

**Final lever ranking (2026-11-22, all token-exact A/Bs unless noted).**
1. Verify row count and tile (S3/S7, landed): k=2 plus the fp8/attention tiles
   took verify 113.8 -> 73.3 ms/step and spec 20.5 -> 24.45 tok/s; this is the
   only lever with a large measured full-wall effect.
2. Seed-only draft prefill (S6, landed): +2.2% wall on top of the k=3 arm,
   stacking cleanly with S7 (k=2 on top of S6 won 12/12).
3. S2/S5 commit and draft gap-shrinkers (landed, small): a few percent at most;
   neither changes the sign.
4. S8 hit-D2D (reverted): zero hits at a fresh prefill, so no combination with
   S9's pool can create a win.
5. S9 shared pool (closed): 1792 slots lose 3% even before any fp16 draft; a
   shared NVFP4 bank cannot hold the fp16 draft, so the pair cannot recover.
6. S10 fp16 draft at 1024 (closed at control): the precision gain can remove at
   most one k=2 step, while the capacity loss costs ~0.95 s.
7. S4 beam, grouped-gemv sweep and C2 device relay (closed negatives): no
   measured accept or wall win.

Capacity beats speculation on this 8 GiB card: every lever that trades target
slots for draft precision or hit logic lost. Spec stays parked per decision
201 at 0.955x plain.

### Reconciled full wall (2026-11-22, instrument pass)

Two review questions were resolved without an engine change: (a) the spec
prefill now prints its two passes separately, and (b) the CUPTI verify filter
is the exact 80-fp8-call signature, reconciled to 36 segments for 36 steps
(the old 38-segment cut admitted two prefill chunks and diluted the span).
Four `FERRUM_SPEC_PROFILE=1` runs of the clean prompt at 2048 slots, k=3,
greedy, 128 tokens, captured, with both S3 flags on, give:

| quantity | measured |
|---|---|
| target prefill (one-off) | 1282 ms in every run |
| draft prefill (one-off, sequential) | 439-449 ms |
| draft phase | 151-159 ms / 36 steps (4.2-4.4 ms/step) |
| verify phase | 3364-3437 ms / 36 steps (93.4-95.5 ms/step) |
| commit phase | 127-155 ms / 36 steps (3.5-4.3 ms/step) |
| full spec wall | 5.49-5.59 s, 22.9-23.3 tok/s |
| plain wall | 4.99-5.02 s, 25.5-25.6 tok/s |

The phase timers and the CUPTI exact cut now agree (94.17 ms/step in the
paired trace). Timed work sums to ~5.37 s; the residual to the ~5.53 s wall
is ~4 ms/step of host glue, not hidden GPU work. That closes the review's
"story A vs B" question: the verify really is ~94 ms, and the missing wall
time is the **441 ms sequential draft prefill**, which the old estimate put
at ~0.3 s and story A omitted entirely.

Derived consequences (not new measurements): perfect 3/3 accept removes 4
steps but not the draft prefill, giving ~5.10 s / ~25.1 tok/s -- still below
plain. The old S6 derivation assumed the 441 ms timer was pure wall. It was
not: after S6 landed (decision 205) the paired profile shows the sync moving
into the first steps (draft +225 ms, commit +112 ms over 36 steps), so the
measured wall is 5.40 s / 23.65 tok/s, not ~5.09 / ~25.1. The full S6 A/B is
below; S4's coverage gate still leaves no measured accept path (top-2 28/32
= 0.875 at the weak position). Logs: `/tmp/opencode/s4-ab/instrument/`.

### S6: seed-only draft prefill (2026-11-22, decision 205)

| quantity | full draft pass (`FERRUM_SPEC_SEED_ONLY=0`) | seed-only (default) |
|---|---:|---:|
| draft prefill (one-off) | 440 ms | 2 ms |
| draft phase / 36 steps | 148 ms | 373 ms |
| verify phase / 36 steps | 3393 ms | 3317 ms |
| commit phase / 36 steps | 143 ms | 255 ms |
| spec wall, paired profile | 5.53 s | 5.35 s |
| spec wall, 6-rep A/B median | 5.52 s | **5.40 s** |
| spec tok/s, 6-rep A/B median | 23.2 | **23.65** |

The A/B is 12 reps, one process per rep under `prlimit`, mirrored order
`on,off,off,on,on,off,off,on,on,off,off,on`, clean prompt, greedy, k=3, 128
tokens, 2048 slots, graph on. Every rep is token-identical, accept 91 drafts
over 36 steps with `[34, 32, 25]` per position, and ON wins 6/6 with paired
savings 0.06-0.14 s. Plain stayed 25.5-25.7 tok/s, so the ratio moves
0.905x -> 0.924x. The sync that used to sit at the end of the draft prefill
now sits in the first steps' draft and refresh-commit work, which is why the
~0.44 s timer cut becomes ~0.12 s of wall. Logs: `/tmp/opencode/s6-ab/`,
`/tmp/opencode/s6-{on,off}-128-profile.log`.

### S7: k=2 / three verify rows (2026-11-22, decision 206)

| quantity | k=3, four rows | k=2, three rows (default) |
|---|---:|---:|
| steps over 128 tokens | 36 | 44 |
| drafts accepted / step | 91 / 2.53 | 83 / 1.89 |
| draft phase / step | 10.4 ms | 5.45 ms |
| verify phase / step | 93.3 ms | **73.3 ms** |
| commit phase / step | 7.0 ms | 8.2 ms |
| phase total | 3945 ms | 3826 ms |
| spec wall, combined 12-rep A/B median | 5.37 s | **5.235 s** |
| spec tok/s, combined 12-rep A/B median | 23.85 | **24.45** |

Both A/Bs are mirrored six-rep orders (the second reverses the first), clean
prompt, greedy, 128 tokens, 2048 slots, graph on, one process per rep under
`prlimit`. All 24 reps are token-identical; k=2 wins 12/12 paired comparisons
with a 0.15 s median saving. The confirmation's two k3 reps stalled to 6.11
and 6.01 s, so medians are the headline. The `-21%` verify cut is the union
row removal, not a kernel change; the extra eight steps cost less than the
removed fourth row. Plain stayed 25.5-25.7 tok/s, so spec is 0.955x, still
short of break-even. Logs: `/tmp/opencode/s7-ab/`, `/tmp/opencode/s7-ab2/`,
`/tmp/opencode/s7-k{2,3}-profile.log`, `/tmp/opencode/s7-default-gate.log`.

### S8: prefill hit-D2D (2026-11-22, decision 207, no win)

FreeToken gathers already-resident expert rows device-side and sends only the
misses. Our whole-layer prefill double buffer streams every row, so item 8
proposed the same split at 2048 slots. The estimate of ~20% resident routes
came from decode traces; a fresh prefill is different:

| quantity | measurement |
|---|---|
| resident rows at prefill entry | 0 / 10240 in both gate engines |
| whole-layer DMA prefill | 1281 ms (S6+k=2 baseline) |
| hit-D2D with `index_copy` misses | 1778 ms, token-exact (24 tokens) |
| hit-D2D with batched-DMA misses | 1284 ms, token-exact (24 and 128 tokens) |
| k=2 phases / 44 steps, DMA arm | draft 275, verify 3214, commit 409 ms |
| k=2 baseline phases / 44 steps | draft 240, verify 3227, commit 359 ms |
| one 128-token wall, DMA arm vs baseline | 5.29 vs 5.235 s |

`FERRUM_PF_HIT_TRACE=1` printed `misses=10240/10240 (100.0% misses)` twice:
the gate builds one engine per arm and `reset_staging` follows graph capture
(decision 164), so the LRU is cold when the prompt's prefill begins. A second
request in the same process could find hits, but that is not the benchmark,
and a shared slot pool (item 9) cannot create them either. The prototype's
device-slot plan, persistent row lists and A/B flag were reverted; no code or
flag remains, and `moe_prefill_hit_d2d` stays out of MVP scope. Logs:
`/tmp/opencode/s8-{off,hit,hit-dma}-24.log`,
`/tmp/opencode/s8-hit-128-profile.log`. Full history in `DONE.md` decision 207.

### S9: shared slot pool (2026-11-22, decision 208, no code)

| quantity | 1792 target slots (shared-pool arm) | 2048 target slots (baseline) |
|---|---:|---:|
| spec wall, 6-rep mirrored median | 5.39 s | **5.235 s** |
| spec tok/s | 23.75 | **24.45** |
| plain tok/s | 24.78 | **25.63** |
| verify phase / 44 steps | 3363-3380 ms | 3218-3234 ms |

Keeping 2048 target slots while sharing the draft bank would need a `BLOCK_C`
kernel recompile and save no VRAM (the two separate allocations already total
the same slots); dropping to 1792 measurably loses ~3% spec throughput and
~3% plain. All 12 reps were token-identical with accept `[42, 41]`. Two 2048
reps stalled on host jitter (5.88/7.09 s, draft/commit spikes), so medians are
the headline and even the four clean 2048 reps beat every 1792 rep. The gate
half of item 9 was already shipped in decision 193. A shared NVFP4-width slot
cannot hold an fp16 draft bank, so this is not an enabler for item 6 either.
No refactor was attempted. Logs: `/tmp/opencode/s9-ab/`.

### S10: fp16 draft / 1024 slots (2026-11-22, decision 209, no code)

| quantity | NVFP4 draft, 1024 slots (control) | NVFP4 draft, 2048 slots (baseline) |
|---|---:|---:|
| spec wall, 6-rep mirrored median | 6.18 s | **5.235 s** |
| spec tok/s | 20.71 | **24.45** |
| plain tok/s | 21.9 | **25.52** |
| verify phase / 44 steps | 4099-4183 ms | 3220-3228 ms |

The control was the item-6 gate: it isolates the slot loss from the draft's
dtype before any converter change. All 12 reps were token-identical with
accept `[42, 41]`; two 2048 stalls (5.81/5.87 s) were host jitter, so medians
are the headline and even the four clean reps beat every 1024 rep. At k=2 a
step accepts at most 2 drafts, so 83/44 = 94.5% of the ceiling leaves at most
one step (~0.07 s) for precision to win against a ~0.95 s capacity deficit.
An fp16 draft bank needs ~1.5 GiB instead of 433 MiB and would force an even
smaller target cache. No converter, bank source, dense path or flag was
changed. Logs: `/tmp/opencode/s6-control-ab/`.

**Stop condition (revised 2026-11-22):** after S2 + S3 (+follow-ons) + the
S4 coverage probe at the declared standing, if the break-even deficit does
not flip sign in an interleaved n>=6 A/B on a matched trajectory, record the
negative here and in `DONE.md` and park spec. Phase 3 serving remains the
durable win; a parked spec costs nothing there. Record either verdict with
the card-level framing: **on this 8 GiB card capacity beats speculation for
both engines** -- FT's best spec (35.52 window at 1024 slots) is slower than
FT's own plain at 2048 (36.66), and our spec loses at every measured slot
count, because the draft bank and the 4-row union compete for the VRAM that
would otherwise shrink the copy. Spec is viable here only if the verify's
dense stage gets cheap; if S3's bundle cannot do it, nothing else will.

## Standing measured facts (do not re-measure)

### Spec harness facts (S0, 2048 slots, 2026-11-22)

- **Standing**: 2048 slots, MTP FTW, text-only, captured, 40 W; clean 442-token
  prompt, greedy, k=3, 128 output tokens, one process per run under `prlimit`.
- **6-rep interleaved A/B**: plain 25.667 / spec 19.667 tok/s mean (medians
  25.700 / 20.050), full generate wall; ratio median 0.779x. All six
  token-identical; 36 steps, 91/108 drafts accepted, per-position [34, 32, 25],
  0 margin hits.
- **Phase split** (median over 36 steps): draft 4.07 / verify 113.79 / commit
  7.69 ms/step; verify is ~93% of phase ms. Rep 5's commit was a 29.56 ms host
  stall; the other five commits are 7.31-8.39 ms.
- **Prefill** (one plain token at each slot count): ~1.34-1.37 s, flat above
  512 slots; the whole-layer MoE overlap is on.
- **Peak VRAM** (nvidia-smi, 1 s sampling): 4965 / 5829 / 7557 MiB at 512 /
  1024 / 2048 slots.
- **FreeToken bracket**: 1024 slots plain 29.54 / spec 35.52 tok/s (1.202x,
  accept 0.960, 128/128 exact, 1 rep); 2048 plain 36.66 tok/s with
  `--memory-ratio 0.98`, spec OOM on the extra 1024 MiB draft bank.

### S2 commit-fusion facts (2026-11-22, decision 198)

- **Standing**: same as S0 (2048 slots, MTP FTW, text-only, captured, clean
  prompt, greedy, k=3, 128 tokens, 40 W, one process per rep under `prlimit`).
- **6-rep order-balanced A/B** (`0,1,1,0,0,1`; 0 = row-by-row replay plus
  full-head refresh, 1 = `gdn_replay` plus last-row-only head), all six
  token-identical, 36 steps, 91/108 drafts accepted, accept 2.53/step, 0
  margin hits, per-position [34, 32, 25] in every rep:
  - commit ms over 36 steps: baseline 432 / **318** / 378, S2 123 / **108** /
    107 (medians 378 vs 108, i.e. 10.50 -> 3.00 ms/step). Rep 1's baseline
    carried a host stall (spec 8.50 s); excluding it the baseline commit
    median is 348 ms.
  - plain tok/s: baseline 25.3 / 25.6 / 24.9, S2 25.5 / 25.4 / 25.5
    (medians 25.4 / 25.5).
  - spec tok/s: baseline 15.1 / 19.8 / 18.4, S2 20.6 / 20.6 / 20.7
    (medians 18.4 / 20.6); full-wall ratio medians 0.724x -> 0.808x.
    **The 18.4 median is stall-contaminated** (the 15.1 rep is the disclosed
    8.50 s host stall; excluding it the median is 19.1, and the same code
    measured 20.05 at S0). The honest wall change is about +0.5 to +1.5
    tok/s, inside the repo's ~5% single-run spread. The commit cut is the
    reliable S2 result: both arms ran the new code with the flag off, so
    both paid the same stash copies. Those copies are also why the A/B's
    10.50 ms/step baseline differs from S0's 7.69, and why the quoted
    baseline sub-phases (GDN 9-15 ms, refresh 233 ms over 36 steps) sum to
    only ~6.9 ms/step: ~3.6 ms/step of it is unattributed stash work.
  - S2 commit sub-phases (ms over 36 steps): GDN 7 / 11 / 7, refresh 100 /
    111 / 100, rollback and one-row 0. The GDN cut alone (S2(a)) was
    end-to-end neutral in an earlier 6-rep A/B (spec 19.8 -> 20.0 tok/s);
    the head cut is what moved the wall.
- **Gates**: `gdn_replay_matches_row_by_row_bit_for_bit` (real CUDA,
  bit-exact), `ferrum_kernel.selftest --interp` (gdn-replay state rel 0),
  `scripts/check-kernels.sh` PASS, `nix build .#kernels` with the new
  cubin, `cargo fmt --check`, `cargo clippy --all-targets` with and without
  `cudarc`, `cargo test` (450 passed, 7 ignored).

### Verify dense-stage probe (2026-11-22, `scripts/fp8-gemm-small-m.py`)

- Vehicle caveat first: the probe runs the repo's kernel source through the
  FreeToken reference venv (torch 2.14.1+cu130, triton 3.8.0) as a JIT
  lowering, because the devshell pythonEnv's torch is CPU-only
  (`torch.version.cuda is None`, contradicting the old flake.nix comment).
  It is not the committed AOT cubin; quote the small-M/128 ratio, not the
  absolute number, and gate the engine change on the Rust-side cubin A/B.
- fp8 projections at m=4, calls-weighted ms/step, 8 weight instances rotated
  per launch so the 32 MiB L2 cannot serve repeats: bm128 15.36 (256/134/157/
  207 us per call across the four shapes) vs **bm16w8 4.50**, bm32w8 5.15,
  bm32w4 5.05, bm8w4 4.78; the m=1 split-K gemv pair measures 5.94 in the
  same probe (engine committed path: 4.31). Per-shape winners sit at
  ~255-265 GB/s, the measured HBM read roofline.
- All small-M variants are **bit-exact** against the bm128 tile at m=4
  (BLOCK_K unchanged, so per-row K accumulation order does not move).
  Projected onto the CUPTI baseline: fp8 28.8 -> ~8.4-9.6 ms/step.

### S3: the 16-row fp8 tile -- measured facts (2026-11-22)

- Shipped as a second cubin, `fp8_gemm_small_m`, from the same Triton source
  with `BLOCK_M = 16` and the same N/K tiles, warps and stages.
  `Fp8Linear::gemm` dispatches it for `2 <= M <= 16` (the verify's `k+1 = 4`
  rows and decision 182's K=16 serving batch; the original cap was `2..=8`,
  extended in decision 202); m=1 keeps the split-K gemv and prefill keeps the
  128-row tile. `FERRUM_FP8_SMALL_M=0` selects the old tile for A/B.
  Bit-exactness is gated on device
  (`fp8_small_m_gemm_matches_the_128_row_tile_bit_for_bit`, zero mismatched
  bf16 outputs at m=4 and m=16 across all four real weight shapes) and in
  the Python selftest at m=4/zero mismatches.
- **6-rep order-balanced A/B** (order `0,1,1,0,0,1`; clean prompt, greedy,
  k=3, 128 tokens, 2048 slots, captured, 40 W, one process per rep under
  `prlimit`, all six token-identical, 36 steps, 91/108 drafts, accept 2.53,
  per-position [34, 32, 25], 0 margin hits); medians, 128 tile -> 16 tile:
  - verify 4093/4095/4099 -> 3401/3421/3425 ms over 36 steps, i.e.
    **113.75 -> 95.03 ms/step** (-18.72, inside the projected -19-20);
  - spec 20.5/20.5/20.6 -> 23.1/23.1/22.9 tok/s (median 20.5 -> 23.1),
    plain 25.5 in both arms, full-wall ratio 0.804x -> 0.906x;
  - draft 148 -> 152 ms and commit 118 -> 122 ms over 36 steps are flat
    (rep 6's commit 167 ms is a host stall: its GDN timer is 37 ms against
    8-12 in the other five); no claim outside the verify stage.
- **Paired CUPTI verify traces** (one process per arm, spec-first, same code
  and trajectory), filtered to the exact 36 verify steps: 80 `_fp8_gemm_kernel`
  calls, 40 `_index_copy_multi_kernel` calls, no split-K gemv and no
  prefill-sized segment: span 112.38 -> 94.17 ms, union busy 107.21 ->
  88.96 ms (-18.25), sum 118.32 -> 100.08 ms. `_fp8_gemm_kernel` is
  28.566 -> 10.205 ms/step (-18.36) at a fixed 80 calls/step; every other
  top kernel is flat (`_index_copy` 60.18/60.22, `_nvfp4_gemv` 8.33/8.35,
  attention stage1 2.96/2.96, cast 4.07/4.05). The original 38-segment cut
  (span 127.23 -> 108.93) admitted two prefill chunks; the exact cut
  reconciles with the phase timer's 95.03 ms/step. The residual fp8 floor
  is 10.16 ms/step (ratio 0.358 of the 128 tile), above the JIT probe's
  bm16 ideal of 8.44-9.66 (0.293): that is the AOT-vs-JIT gap, resolved in
  the cut, not the floor. Filter: `/tmp/opencode/s4-ab/cupti-reconcile.py`.
- **Verdict:** the verify is now below the pre-registered 100.3 ms/step
  verify budget, but the end-to-end exchange still loses: the full spec step
  includes untimed host overhead, so spec 23.1 vs plain 25.5 tok/s is a
  large gap-shrinker, not a sign flip. The follow-on bundle is now measured
  closed: the grouped gemv retune was a negative result, the attention stage1
  tile banked -1.80 ms/step (exact 36-step CUPTI: 2.917 -> 1.248 ms/step),
  and S4's accept coverage failed its gate (see "Reconciled full wall"
  below). Neither the bundle nor accept flips the wall at this prompt length.
- **K=16 serving batch (decision 202, durable win):** the same cubin's
  dispatch was widened from `2..=8` to `2..=16`, so decision 182's K=16
  default stops paying the 128-row tile. `dispatcher_batching` at K=16,
  24 tokens/request, graph on, one process per rep under `prlimit`, order
  `0,1,1,0,0,1`, all six batched token checksums equal: aggregate decode
  95.7 / 96.5 / 95.9 -> 119.1 / 118.5 / 117.6 tok/s (medians 95.9 ->
  118.5, +23.6%) over 384 tokens in 4.01/3.98/4.01 -> 3.22/3.24/3.27 s.
  Serial per-rep rates were 30.6-33.5 tok/s, so the batching multiplier
  moved from ~3.0x to ~3.6x. The device gate now covers m=4 and m=16 at
  all four real weight shapes with zero bit differences. Logs:
  `/tmp/opencode/s4-ab/batch-ab/`.
- **K=16 attention stage1 (decision 203, smaller durable win):** the same
  `BLOCK_N = 32` cubin's dispatch was widened from `2..=8` to `2..=16`; no
  new cubin or kernel source. Numerics at m=16 are bit-exact (0/65536 bf16
  outputs differ), and the m=4 ULP tolerance is unchanged. Two order-balanced
  six-rep batched A/Bs (the second with mirrored order, `FERRUM_FP8_SMALL_M=1`
  fixed in both, all 12 checksums equal): 118.7/117.4/117.8 vs
  121.4/119.4/120.9 then 117.9/119.2/120.6 vs 118.4/117.1/118.5 tok/s;
  combined medians 118.1 -> 120.0 (+1.6%, first run +2.2%, confirmation
  +1.1%). Paired CUPTI at 3950 stage1 calls per arm: 47.90 -> 33.88
  us/call (-29%), 189.2 -> 133.8 ms total; other kernels drifted
  common-mode under the tracer, so the traced wall (+0.9%) is not the
  headline. Logs: `/tmp/opencode/s4-ab/attn16-ab{,2}/`.

### Spec harness facts (2026-11-22, commit `3ac68c3`)

- **Device argmax + one-sync verify readback**: token-identical, no wall win
  (spec 13.40 vs 13.40 mean/median over 6 interleaved reps; verify 6144.3 vs
  6183.0 ms; plain 15.87 vs 15.80). Kept as structure: the `[k+1, vocab]`
  logit D2H is gone from the captured verify path (`argmax_last_f32` cubin).
- **Phase split at the 384-slot standing** (mean over 35 steps): draft 3.84 /
  verify 175.09 / commit 8.79 ms/step; accept 2.63/step (0.876/draft),
  per-position [34, 32, 26]; 0 margin hits. Verify is 93.3% of phase ms.
- **Plain decode in the same process**: 15.87 tok/s full-wall => ~42.4 ms/step
  decode-only; `FT_PROFILE_HOST` plain-phase window corroborates (step 40.0,
  sync 38.3, launch 0.98, host 1.7). That window sampled zero spec steps.
- **Memory** (nvidia-smi 1 s sampling): peak 4706 MiB, plateau ~3.30 GiB, both
  arms; FreeToken plain peak 7039 / plateau 3997, spec 7081 / plateau 5065
  (different KV policy: FT allocated 144132/56160 KV tokens against our 4096).
- **FreeToken 384-slot arm** (single rep): plain 23.40 / spec 25.84 tok/s
  (decode window), 1.104x, accept 0.960, token-exact; `moe_cache_size=384`
  verified in their source to be expert slots, auto off, serial expert load.
- **FreeToken spec ratio vs cache size**: 1.06x same-cache HTTP (decision 152),
  1.67x offline API at 1072 slots (decision 185), 1.104x at 384 slots
  (2026-11-22). Their spec pays only when the cache is not starved; ours has
  only ever been measured as a loss (0.59x -> 0.845x).

### Rooflines (this box, measured; decision-88 verification)

| probe | rate |
|---|---|
| D2D copy (read+write) | 265 GB/s |
| pure-read reduce | 282 GB/s (read roofline ~330-350) |
| pinned H2D | 14.4 GB/s |
| theoretical HBM | ~384 GB/s |
| PCIe link (NVML) | Gen4 x8, ~15.75 GB/s theoretical |

### Expert-miss economics (R15 S13, R19 addendum; trace + validated simulator)

- Slot = 1.695 MiB; a miss costs **119-143 us** (1.695 MiB at ~12.8-14.2 GB/s).
- Clean prompt, 2048 slots: **~98-102 misses/step** of 320 fetches.
- Policy space is bounded: Belady MIN (perfect future) 80.8 vs LRU 97.96
  (-17.5%); no online policy (SLRU, 2-hit admission, TinyLFU, per-layer hot
  sets, LFU) found 1%. Temporal route overlap 29.5%; a one-layer prefetch
  installs 0.00 experts.
- Capacity: auto resolves 2048 (the `BLOCK_C` ceiling); VRAM would allow ~2292
  (free 4396 MiB at planner time, 512 MiB reserve, 1.695 MiB/slot). Sub-512
  slots additionally disable the prefill whole-layer overlap
  (`2 * num_experts`), which is a separate, larger prefill cost.

### FreeToken 0.2.1 decode kernel inventory (R24, torch.profiler, 16 steps, ms/step)

`fast_index_copy_multi` 12.374 (C++ kernel, fixed 6x8 grid) | CUTLASS SM120 TMA
fp8/bf16 GEMM 4.102 | `_decode_nvfp4_marlin_kernel` 1.550 (routed) | sm89
e4m3bf16 GEMM 1.355 | `_nvfp4_gemv_kernel` 0.879 (head) |
`_nvfp4_gemv_splitk_kernel` 0.395 (80 calls; the shared expert per the
attribution caveat above) | `fused_sigmoid_gating_delta_rule_update` 0.322
(FLA GDN) | cublas gemvx 0.263 + 0.104 | `_lru_ensure_kernel` 0.190 | splitK
reduce 0.148 | `_fused_add_rmsnorm_kernel` 0.095 | `_static_quant_kernel`
0.092 (W8A8 prefill) | `_router_triton_kernel` 0.078 (sglang) |
`_decode_grouped_stage1_kernel` 0.067 + stage2 (staged split-K paged
attention; flashinfer under `fi`). Sum ~22.0 of 22.65 ms busy.

### FerrumTorrens decode kernel table (CUPTI, ms/step)

R24 (52 steps, pre-`ensure_experts`): `_index_copy_multi` 14.6 |
`_shared_expert_nvfp4_phase1` 13.7 (starved; unstarved ~1.7) |
`_fp8_gemv_splitk` 5.1 | `_nvfp4_gemv` 2.3 (routed) | `_ensure_experts` 1.9 |
head GEMV 1.05 | paged attention 0.92 | `_shared_expert_nvfp4_phase2` 0.87
(unstarved ~0.19). Post-landing A/B (2026-11-16, 51 steps): copy 12.6,
phase1 11.6 starved, `_fp8_gemv_splitk` 4.31, `_nvfp4_gemv` 1.81,
`_ensure_experts` 0.36, head 0.81, attention 0.73; sum 36.1, union 23.4,
stream 18 (compute) 22.3, stream 13 (copy) 13.5. 1974 compute + 101 copy
kernels per step vs FT's ~800; 969.5 compute nodes/step after decisions
188-193.

### Toolchain fact: no committed cubin vectorizes (2026-11-16)

Triton's JIT specializes every pointer argument to `tt.divisibility = 16` before
lowering, and that is what makes a contiguous load lower to `ld.global.v4.b32`.
The AOT path (`triton.compile(ASTSource(fn, sig, constexprs))`, no `attrs`)
skips that step, so AxisInfo sees alignment 1 everywhere and the coalescing pass
picks `sizePerThread = 1`. Measured: **all committed cubins issue scalar
global accesses only** (0 vectorized loads or stores in the PTX; SASS confirms
`LDG.E`/`STG.E` 32-bit in `index_copy`). Passing the attrs by hand takes a plain
copy kernel from 8 x `b32` to 2 x `v4.b32` per thread.

For the staging copy this does not matter (13.0 vs 12.9 GB/s, measured), and a
base pointer loaded from a device table cannot be hinted anyway (`tl.assume` and
`tl.multiple_of` are both dropped by the int-to-pointer cast). It is open whether
the GEMVs, norms or attention would gain: anything reading a *contiguous*
activation would, and the kernel-argument pointers are all allocator-aligned. A
first measurement would add `attrs` in `aot._compile_one` for one kernel, compare
its PTX, and CUPTI the per-kernel time. Do not change the AOT contract globally
without that check, since a wrong divisibility claim is a misaligned access.

### FreeToken serving baselines (2026-10-20, `scripts/freetoken_probe/baselines.py`)

pp **366.2 +/- 1.3** at 476-478 tokens and **725.0 +/- 3.1** at 1878-1879; K=4
aggregate **25.17 +/- 0.05**, serial **11.70** (n=5 each; raw HTTP,
nonce-prefixed prompts so radix never serves;
`PYTORCH_ALLOC_CONF=expandable_segments:False` required with
`--cuda-graph-max-bs 4`). Their prefill fit: ~0.87 s fixed per request plus
~1086 tok/s marginal.

### CPU-miss economics (R17, `ft bench bw`, 2026-11-10)

CPU STREAM read 48.6 GB/s; CPU-MoE 22.5 GB/s (15 threads, avx512bf16+vnni);
PCIe linear 14.35, gather 13.2; ratio **1.70x, below the 2.0x hybrid bar**
(FT's own threshold agrees: it recommends `offload` on this host). Under
overlap contention the CPU drops to 16.0 GB/s = 1.21x. CPU-side miss compute is
not worth implementing here.

### FTW format divergence

Our converter writes NVFP4 global scales as fp16 (161 tensors); FreeToken
0.2.x's reader demands fp32 and refuses our FTW. Like-for-like reference runs
need their own `ft checkpoint` output (R16 used
`.model-cache/bench/ftw-ref-14119b8`). Open whether their fp32 assumption is
required or our fp16 is a legitimate saving.

## Measurement discipline (durable rules)

- **Clean prompt only**: `FERRUM_SMOKE_PROMPT="$(cat bench/prompt-clean.txt)"`.
  The old prompt2.txt carried a shell artifact and produced degenerate
  trajectories on every arm; never run it.
- **Rank a captured-step optimization only by a captured A/B** (R15 S8 rule):
  eager substep deltas with per-boundary syncs inflate op-soup costs and are
  not predictive. CUDA events recorded inside a stream capture read back as
  capture-time host deltas (R19); use CUPTI for captured attribution.
- **Sub-5% claims need CUPTI device-busy** or n>=8 order-balanced wall A/Bs;
  single runs vary ~5%. "No safe win" is an acceptable result; record it.
- **Report misses/step with every decode tg**; match trajectories across arms.
- **State the window with every throughput number**: full generate wall or
  decode window, prefill in or out, slots, FTW, power. The 2026-11-22 report
  compared our full-wall tok/s against FreeToken's decode-window
  `predicted_per_second`; the honest like-for-like spec gap is ~1.26-1.45x,
  not the 1.93x its bottom line implies.
- **Never OOM the host**: one model-loading process at a time, always under
  `prlimit --as=68719476736`; gated tests one by name with `--test-threads=1`;
  check `MemAvailable` before loading (full protocol in AGENTS.md).
- Both engines measured on identical prompt text, greedy params, token count,
  power cap and cache size; FT's server defaults to temp 1.0 / top_k 20, so
  pass them explicitly on `/v1/completions`.

## Closed levers (measured no-gos; do not re-chase)

Copy/misses: in-kernel host fetch (S1: -6.6%; the bulk copy is bandwidth-bound,
in-kernel host reads are latency-bound) | one-layer-lookahead prefetch
(installs 0.00 experts; the predicted experts are already resident) | per-layer
cache partitioning (+0.2-1.4% worse) | LFU / warmup pins / random victim
(decision 162; the sign depends on the prompt) | capacity past ~2292 (BLOCK_C
power-of-two + 8 GiB card) | CPU-side miss compute (1.70x < 2.0x bar, R17) |
copy-stream priority and bounded copy grid (R22: mechanism changes, step
unchanged) | DMA batch copy for decode (needs the miss list on the host; a
per-layer D2H costs more than it saves).

Speculative (2026-11-21/22 additions): device hidden relay for the refresh draft
(token-exact, ~0.3% wall, host profile unchanged; the host -> device hidden
round trip is below the sync floor) | four-row NVFP4 shared expert (bit-exact
and token-exact, but +422.5 ms kernel time over the 62-step CUPTI trace and
21.3 -> 20.9/21.0 tok/s single reps; four accumulations per weight tile in one
CTA cost more device time than the graph nodes removed) | verify accumulate
hand-off (decision 194: -48 nodes/verify step, span flat) | batched draft-head
argmax (-3.9 `cuStreamSynchronize` calls/step, ~0.8% wall, inside noise) |
trust-scan short-circuit (the scan it skips is ~0.4 ms/step, not a lever) |
device argmax + one-sync verify readback (`3ac68c3`: token-identical, no wall
win; kept as structure) | per-row hidden/token D2H in batched form
(decision 187; a small real win, readback now exhausted) | speculative expert
prefetch (decision 95: 0% of misses were routed by the previous token).

Compute: GDN block fusion / conv fusion / `ba` cast hoist (S2: the block is
compute, recur 0.51, conv 0.72) | standalone small-N dense GEMV and simple
shared-epilogue fusion (S7: <1%) | decode-kernel driven prefill attention
(decision 117: -3.8%/-19.4% pp; a revisit needs a batched K/V-sharing kernel) |
W8A8 Triton GEMM (decision 108: +8.1% batched but breaks the batched-vs-single
exact argmax) | fp8 KV (decision 110: size the KV pool instead) | FLA prefill
chunk kernels (decision 111: the recurrence is 0.19 ms/token) | device sampling
+ pinned readback (R23: 0.23 ms = 0.8%) | step-spanning pipeline (R23: 0.95 ms
= 3.4% ceiling, large change) | decode capture as a lever (eager ~= captured;
R16).

Structural: speculative decode at this cache size (R14/R14b: 0.44-0.92x; with
exact trajectories it was 0.59x at k=3/2048 slots (decision 184), ~0.87-0.92x
after full-history drafting and batched reads (decisions 186-187), 0.845x at
the 384-slot MTP-FTW standing (2026-11-22); a verify row is cheaper than a
token but accept 0.876/draft is still below the exchange threshold, and
FreeToken's own MTP is 1.06-1.07x same-cache HTTP, 1.67x offline at 1072
slots, 1.104x at 384. The remaining plan is Phase S, not a re-chase of
readback or node count alone) | mmap zero-copy dense loads (decision 72).

**Below-noise closures re-opened as geometry items (Phase 2):** bitonic
`lru_ensure` (R8.0b), the fused router (R8.1/S10), split-K decode attention
(R8.3/S9). They were measured neutral at ~+/-5% noise, not measured to be zero;
R24's per-kernel table shows 5-10x per-call gaps on exactly these stages.

**Re-opened closures now settled:** the fused gated-RMSNorm tail (S8, -2.5%
captured) and R9.2's fused q/k + gated norms (-6.4%) were blamed on fusion.
S8 is now **landed as a win** (decision 174: the cubin was already committed and
unused; 12 nodes -> 1 per GDN layer, span -1.0 ms), so the old result measured a
different thing -- the earlier attempt fused *and* re-tiled. R9.2 stays closed on
its own measured number.

## Vision encode staging (2026-11-22, decision 204)

Decision 157's streamed tower paid ~176 ms/encode over a fully-resident tower
(376 vs ~200 ms) for one blocking pageable H2D plus one full `synchronize()`
per weight. That premium is gone: the widened f32 weights are copied once into
one page-locked buffer in the process-level host-weight cache, and each `stage`
call issues one `cuMemcpyBatchAsync` from a fixed source range into the
two-slot ring on the device stream. Copies and GEMMs share that stream, which
orders slot reuse without the sync; a page-lock failure or
`FERRUM_VISION_ASYNC_STAGE=0` falls back to the old path. Because the device
tower is rebuilt per image but the host cache is not, the pin is paid once per
process (cold build 2084 ms, warm rebuild 1 ms).

Two mirrored order-balanced six-rep A/Bs (one fresh process per rep under
`prlimit`, 5 encodes per process after a warm-up) moved steady-state encode
from **490.6 to 194.1 ms median (2.53x, -60.4%)**; each run alone was 2.51x and
2.44x. The new figure matches the fully-resident ~200 ms, so streaming no
longer costs anything measurable. Numerics are unchanged: the host-oracle gate
passes at mean rel 1e-5, max 2.8e-4. This is a one-time per-tower cost on image
requests, not a decode or prefill lever. Durable numbers and commands:
`bench/vision-encode-profile-2026-11-22.md`.
