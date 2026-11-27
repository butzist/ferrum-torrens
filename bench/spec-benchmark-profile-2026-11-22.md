# Speculative Decode Benchmark/Profile (2026-11-22)

> Historical report, reviewed on 2026-11-27. Read `OPTIMIZATION.md`'s audited
> standing and `SPEC_FREETOKEN_QWEN3_5.md` before citing it. Known corrections:
> the offline FreeToken probe used N instead of the server's N-1 for absolute
> tok/s; the host-profile window sampled plain rather than spec steps; the
> Ferrum harness used f32 KV while the FreeToken probe used bf16; and the later
> S7 k=3 phase components sum to 3985 ms, not 3945 ms. Sections describing
> per-row GDN commit, an unattributed verify or pre-S6 code are historical.
> The `/tmp/opencode` raw artifacts referenced below were absent at review.

## Scope

This report records the FerrumTorrens speculative-decode measurements taken on
2026-11-22 for commit `3ac68c3` (`perf(spec): add device argmax verify readback`),
plus the available FreeToken reference numbers. It is **not** an apples-to-apples
Ferrum vs FreeToken A/B unless explicitly labeled as such.

## Environment

- Date: 2026-11-22T07:19:43+01:00
- Repo: `/home/work/Code/ext/ferrum-torrens`, HEAD `3ac68c3`
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, enforced power limit 40.00 W
  (`nvidia-smi --query-gpu=name,power.limit,enforced.power.limit,memory.total`)
- Model: `.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw` (local gated MTP FTW)
- Prompt: `bench/prompt-clean.txt` (`FERRUM_SPEC_PROMPT="$(cat bench/prompt-clean.txt)"`)
- Decode: greedy, `FERRUM_SPEC_TOKENS=128`, `SPEC_K=3`
- Harness config: `FERRUM_TEST_TEXT_ONLY=true`, `FERRUM_TEST_SLOTS=384`,
  `FERRUM_TEST_GRAPH=true` for measured runs unless noted
- Process limit: one model-loading process at a time under `prlimit --as=68719476736`
- Test invocation: prebuilt/cargo test binary, `--ignored --nocapture --test-threads=1`

## FerrumTorrens Candidate Results (device argmax + one-sync verify readback)

### Candidate-only 3-rep check (no interleaved baseline rerun)

Log: `/tmp/opencode/ab-argmax-cand.log`  
Binary: `/tmp/opencode/engine_spec_generate-cand` (prebuilt from `3ac68c3` tree)  
Command pattern:

```bash
FERRUM_KERNEL_DIR=/home/work/Code/ext/ferrum-torrens \
FERRUM_FTW_DIR=/home/work/Code/ext/ferrum-torrens/.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw \
FERRUM_SPEC_PROMPT="$(cat bench/prompt-clean.txt)" \
FERRUM_SPEC_TOKENS=128 SPEC_K=3 \
FERRUM_TEST_TEXT_ONLY=true FERRUM_TEST_SLOTS=384 FERRUM_TEST_GRAPH=true FERRUM_SPEC_PROFILE=1 \
prlimit --as=68719476736 \
/tmp/opencode/engine_spec_generate-cand \
spec_decode_is_token_identical_to_greedy --ignored --nocapture --test-threads=1
```

All 3 reps token-identical (`plain == spec`, 128 tokens, 35 steps, 92 drafts accepted,
2.63/step, per-position accepts `[34,32,26]`, 0 margin hits).

| Rep | plain tok/s | spec tok/s | draft ms | verify ms | commit ms | spec wall s |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 16.0 | 13.4 | 133 | 6129 | 292 | 9.52 |
| A2 | 15.8 | 13.3 | 135 | 6122 | 322 | 9.60 |
| A3 | 16.0 | 13.4 | 135 | 6133 | 309 | 9.53 |
| Mean | 15.93 | 13.37 | 134.3 | 6128.0 | 307.7 | 9.55 |
| Median | 16.0 | 13.40 | 135 | 6129 | 309 | 9.53 |

Phase share of spec step time (mean over 35 steps): draft 3.84 ms/step,
verify 175.09 ms/step, commit 8.79 ms/step; verify is ~93.3% of measured phase ms.

### Prior baseline numbers used for comparison (not rerun interleaved)

Source: conversation checkpoint / prior one-sync A/B (`/tmp/opencode/ab-one-sync.log`,
not rerun in this session):

- Baseline B: mean 12.97 tok/s, median 13.20 tok/s, verify mean 6310 ms (noisy, included 12.4 outlier).
- One-sync A: mean 13.30 tok/s, verify mean 6165 ms.

**Comparison caveat:** no publishable win claimed. Baseline was not rerun as an
interleaved 6-rep A/B against the same kernel/ABI artifact pair in this session;
old baseline binaries were incompatible with the new kernel manifest/ABI.
Candidate is token-identical and non-regressing/promising on this noisy signal.

## FerrumTorrens Profiling Breakdown

### 1) Host/phase profile (captured spec run, `FT_PROFILE_HOST=1`)

Log: `/tmp/opencode/spec-profile.log`  
Host profile: `/tmp/opencode/spec-host-profile.txt`  
Command:

```bash
FERRUM_KERNEL_DIR=/home/work/Code/ext/ferrum-torrens \
FERRUM_FTW_DIR=/home/work/Code/ext/ferrum-torrens/.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw \
FERRUM_SPEC_PROMPT="$(cat bench/prompt-clean.txt)" \
FERRUM_SPEC_TOKENS=128 SPEC_K=3 \
FERRUM_TEST_TEXT_ONLY=true FERRUM_TEST_SLOTS=384 FERRUM_TEST_GRAPH=true \
FERRUM_SPEC_PROFILE=1 FT_PROFILE_HOST=1 FT_PROFILE_HOST_STEPS=8 FT_PROFILE_HOST_SKIP=2 \
FT_PROFILE_HOST_OUT=/tmp/opencode/spec-host-profile \
prlimit --as=68719476736 cargo test --release --features cudarc --test engine_spec_generate \
  spec_decode_is_token_identical_to_greedy -- --ignored --nocapture --test-threads=1
```

Observed run: token-identical, **13.5 spec tok/s**, plain 16.0 tok/s, 35 steps,
92 drafts accepted (2.63/step), phase ms: **draft 134, verify 6117, commit 320**.

Host clock (`Instant`, ms/step, 8 decode steps sampled):

| Metric | mean | p50 | p90 | calls/step |
|---|---:|---:|---:|---:|
| step | 40.021 | 41.173 | 44.208 | 1.0 |
| sync_cpu | 38.321 | 38.258 | 42.806 | 1.0 |
| sync | 38.319 | 38.257 | 42.807 | 1.0 |
| launch | 0.982 | 1.000 | 1.130 | 1.0 |
| launch_cpu | 0.982 | 1.000 | 1.130 | 1.0 |
| readback | 0.339 | 0.237 | 1.206 | 1.0 |
| sample | 0.276 | 0.159 | 1.175 | 1.0 |
| d2h | 0.246 | 0.163 | 0.901 | 1.0 |
| stage | 0.056 | 0.057 | 0.068 | 1.0 |
| emit | 0.002 | 0.002 | 0.004 | 1.0 |
| schedule | 0.002 | 0.002 | 0.002 | 1.0 |
| rows | 0.002 | 0.002 | 0.002 | 1.0 |
| lock | 0.001 | 0.001 | 0.002 | 1.0 |
| host (step-sync) | 1.702 | 1.401 | 3.685 | - |

Interpretation: captured decode/verify host overhead is small; sync dominates
sampled step wall clock. D2H/readback are small after device argmax + one-sync.

### 2) Device stage profile (`FT_PROFILE=1`, uncaptured eager, attribution only)

Log: `/tmp/opencode/spec-ft-profile.log`  
Profile: `/tmp/opencode/spec-ft-profile.txt`  
Command:

```bash
FERRUM_KERNEL_DIR=/home/work/Code/ext/ferrum-torrens \
FERRUM_FTW_DIR=/home/work/Code/ext/ferrum-torrens/.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw \
FERRUM_SPEC_PROMPT="$(cat bench/prompt-clean.txt)" \
FERRUM_SPEC_TOKENS=128 SPEC_K=3 \
FERRUM_TEST_TEXT_ONLY=true FERRUM_TEST_SLOTS=384 FERRUM_TEST_GRAPH=false \
FT_PROFILE=1 FT_PROFILE_STEPS=8 FT_PROFILE_SKIP=2 FT_PROFILE_OUT=/tmp/opencode/spec-ft-profile \
prlimit --as=68719476736 cargo test --release --features cudarc --test engine_spec_generate \
  spec_decode_is_token_identical_to_greedy -- --ignored --nocapture --test-threads=1
```

**Caveat:** `FERRUM_TEST_GRAPH=false` makes this an eager attribution run; it is
not comparable to captured canonical tok/s.

Decode stage totals (CUDA-event, ms/token, 8 steps):

| Stage | mean | p50 | p90 | calls/step |
|---|---:|---:|---:|---:|
| total | 41.370 | 41.256 | 45.702 | 1.0 |
| moe_shared_fused_nvfp4 | 28.588 | 28.671 | 32.561 | 40.0 |
| gdn_qkvz | 2.790 | 2.806 | 2.870 | 30.0 |
| gdn_tail_proj | 1.145 | 1.143 | 1.178 | 30.0 |
| attn_proj | 0.938 | 0.948 | 0.961 | 10.0 |
| attn_sdpa | 0.885 | 0.919 | 0.965 | 10.0 |
| head_gemv | 0.833 | 0.835 | 0.849 | 1.0 |
| moe_gate | 0.574 | 0.574 | 0.591 | 40.0 |
| attn_out | 0.451 | 0.460 | 0.464 | 10.0 |
| gdn_recur | 0.346 | 0.348 | 0.349 | 30.0 |
| head_d2h | 0.303 | 0.296 | 0.606 | 1.0 |
| res_norm | 0.249 | 0.248 | 0.252 | 40.0 |
| post_norm | 0.238 | 0.240 | 0.278 | 40.0 |
| gdn_ba | 0.196 | 0.197 | 0.225 | 30.0 |
| gdn_conv | 0.161 | 0.158 | 0.173 | 30.0 |
| gdn_tail_gate | 0.149 | 0.149 | 0.153 | 30.0 |
| head_alloc | 0.012 | 0.013 | 0.014 | 1.0 |
| embed | 0.011 | 0.009 | 0.019 | 1.0 |
| labeled sum | 37.869 | - | - | - |

Prefill (CUDA-event, 442 tokens, 1 step): **2598.081 ms total, 5.878 ms/token**.

| Prefill stage | ms | ms/token |
|---|---:|---:|
| moe_launch | 1109.521 | 2.510 |
| moe_copy | 869.882 | 1.968 |
| gdn_recur | 189.200 | 0.428 |
| gdn_ba | 78.694 | 0.178 |
| gdn_qkvz | 77.559 | 0.175 |
| attn_sdpa | 52.680 | 0.119 |
| moe_gate | 42.013 | 0.095 |
| gdn_tail_proj | 33.803 | 0.076 |
| attn_proj | 25.105 | 0.057 |
| moe_lru | 19.579 | 0.044 |
| moe_group | 17.616 | 0.040 |
| gdn_tail_gate | 13.445 | 0.030 |
| attn_out | 12.061 | 0.027 |
| moe_shared_gemm | 11.708 | 0.026 |
| gdn_conv | 8.969 | 0.020 |
| moe_shared_epi | 7.528 | 0.017 |
| moe_collect | 5.837 | 0.013 |
| moe_ids | 2.507 | 0.006 |
| post_norm | 1.051 | 0.002 |
| head_gemv | 0.990 | 0.002 |
| res_norm | 0.985 | 0.002 |
| head_d2h | 0.514 | 0.001 |
| attn_store_gather | 0.420 | 0.001 |
| embed | 0.179 | 0.000 |
| head_alloc | 0.011 | 0.000 |

## FreeToken Reference (available, not same-run apples-to-apples)

### Canonical standing (OPTIMIZATION.md, 2026-11-16, not this session)

Source: `OPTIMIZATION.md` "Canonical standing (2026-11-16)". Same box/model family
intent, clean prompt, greedy, captured decode, 50 W requested unless noted; see file
for full caveats.

| Metric | FerrumTorrens | FreeToken 0.2.1 |
|---|---:|---:|
| bs=1 decode | 36.6-39.0 tok/s (mean 37.8, 48-token window) | 36.3-43.4 tok/s |
| prefill pp, clean 442-token prompt | 335.6 tok/s | 366.2 tok/s at 476-478 tokens |
| K=4 aggregate / serial | 26.2 / 16.6 tok/s | 25.17 / 11.70 tok/s |

Spec standing in OPTIMIZATION: Ferrum 0.59x (decision 184, 40 W actual), improved to
~0.87-0.92x after full-history draft/batched reads (decisions 186-187), still loss;
FT same-cache MTP 1.06x (decision 152, HTTP path, different settings).

### FreeToken MTP qualification harness (decision 185, DONE.md)

Source: `DONE.md` decision 185, `scripts/freetoken_probe/spec_qualify.py`,
artifacts `/tmp/opencode/freetoken-spec-qualify-r5/` (recorded previously, not rerun
this session).

- Mode: FreeToken offline `LLM` API, fresh one-process-per-arm runs.
- Config: 1072 equal cache slots, `k=3`, 128 tokens, clean prompt, greedy,
  `attention_backend=auto` (resolved to triton), 40 W actual cap, 1 rep.
- Correctness: all 128 output token ids matched exactly.
- Plain: **21.93 tok/s** (5838 ms).
- Spec: **36.60 tok/s** (3497 ms), **1.67x**.
- Accept: **95/99 drafts accepted (0.960)**.

**Important caveats:**

- Single rep, not order-balanced; not publishable as a stable ratio by itself.
- Offline `LLM` path, not HTTP `/v1/completions` path used by decision 152.
- No FT_PROFILE/FT_PROFILE_HOST/CUPTI device-vs-host breakdown was captured for
  this FreeToken run in available artifacts. `spec_qualify.py` records token ids,
  wall timings and scheduler draft counters; it does not emit a kernel/stage profile.
- Not directly comparable to the Ferrum harness numbers in this report (different
  harness, slots, capture/profiling mode, measurement protocol).

## Why this is not apples-to-apples

1. **No interleaved Ferrum baseline rerun**: candidate compared against prior noisy
   baseline numbers; old baseline binary incompatible with new kernel manifest/ABI.
2. **Harness/config differs from canonical**: MTP FTW, `SPEC_K=3`,
   `FERRUM_TEST_TEXT_ONLY=true`, `FERRUM_TEST_SLOTS=384`, 128 tokens, spec test harness.
3. **Profiler overhead/mode changes behavior**: `FT_PROFILE_HOST=1` adds host timing;
   `FT_PROFILE=1` used `FERRUM_TEST_GRAPH=false` (eager) for attribution.
4. **FreeToken reference is not a same-session matched run**: decision 185 is single-rep
   offline API qualification; canonical OPTIMIZATION numbers are separate protocol.
5. **Power/thermal noise**: laptop enforced 40 W; single-run/spec-harness variance can be
   several percent.

## Apples-to-apples spec A/B (no profiler, 2026-11-22)

**Purpose:** compare candidate `3ac68c3` (device argmax + one-sync verify readback)
against base `98422ba` (pre-argmax verify readback) on the same kernel/runtime
conditions, without profilers.

**Method caveats (important):**
- Interleaved 6 reps `(A1 B1 B2 A2 A3 B3)`, one model-loading process per rep,
  `prlimit --as=68719476736`, clean prompt, greedy, `SPEC_K=3`, 128 generated tokens,
  `FERRUM_TEST_TEXT_ONLY=true`, `FERRUM_TEST_SLOTS=384`, `FERRUM_TEST_GRAPH=true`,
  `FERRUM_SPEC_PROFILE=1`, no `FT_PROFILE*`.
- Same FTW: `.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw`.
- A = candidate binary `/tmp/opencode/engine_spec_generate-cand-ok`, `FERRUM_KERNEL_DIR=/home/work/Code/ext/ferrum-torrens`.
- B = base binary `/tmp/opencode/engine_spec_generate-base-head` built from `98422ba`
  in `/tmp/opencode/ft-base`, `FERRUM_KERNEL_DIR=/tmp/opencode/kernel-base-root`
  (kernel manifest scrubbed of `argmax_last_f32` so base binary can load it).
- **Not fully apples-to-apples in the strictest sense:** A and B are different
  binaries built from different commits and run with different kernel manifests
  (base manifest lacks argmax kernel; candidate uses it). This isolates the code
  change better than the earlier incompatible-kernel attempt, but it is not
  identical-binary/identical-artifact A/B. No FreeToken arm was run.
- All 6 runs token-identical (`test result: ok`, 35 steps, 92 drafts accepted,
  2.63/step, per-position `[34,32,26]`, 0 margin hits).

Raw log: `/tmp/opencode/ab-apples-2026-11-22.log`.

| Rep | Arm | plain tok/s | spec tok/s | draft ms | verify ms | commit ms | MemAvailable kB |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | cand 3ac68c3 | 15.9 | 13.4 | 161 | 6118 | 315 | 27389848 |
| B1 | base 98422ba | 15.8 | 13.3 | 135 | 6219 | 302 | 27504776 |
| B2 | base 98422ba | 15.8 | 13.4 | 134 | 6175 | 306 | 27436688 |
| A2 | cand 3ac68c3 | 15.9 | 13.5 | 131 | 6126 | 311 | 27359696 |
| A3 | cand 3ac68c3 | 15.8 | 13.3 | 157 | 6189 | 301 | 27488532 |
| B3 | base 98422ba | 15.8 | 13.5 | 133 | 6155 | 305 | 27473196 |

| Arm | spec mean | spec median | spec min/max | verify mean | verify median | verify min/max | plain mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A cand | 13.40 | 13.40 | 13.3/13.5 | 6144.3 | 6126 | 6118/6189 | 15.87 |
| B base | 13.40 | 13.40 | 13.3/13.5 | 6183.0 | 6175 | 6155/6219 | 15.80 |

**Read:** no measurable spec wall-speed difference in this harness (means/medians equal,
0.0% delta). Verify phase mean is ~39 ms lower for candidate (~0.63% of verify),
inside noise and not a wall-speed win. Plain decode in the same runs is also
flat (15.87 vs 15.80 tok/s, noise). Device argmax + one-sync readback remain a
**token-identical structural cleanup**, not a demonstrated throughput win.

## Non-speculative plain-decode regression check (same A/B runs)

The 6 interleaved no-profile runs above executed plain greedy decode then spec
decode in the same process/harness. Plain decode tok/s (128 tokens, clean prompt,
greedy, text-only, slots 384, graph on) showed no regression:

| Arm | plain tok/s reps | mean | median |
|---|---|---:|---:|
| A cand 3ac68c3 | 15.9, 15.9, 15.8 | 15.87 | 15.9 |
| B base 98422ba | 15.8, 15.8, 15.8 | 15.80 | 15.8 |

Delta is +0.07 tok/s (+0.4%), inside noise. This is a harness-local regression
signal, not a canonical bs=1 decode standing number (canonical standing uses the
separate protocol in OPTIMIZATION.md; this harness is MTP/spec test config).

## Memory layout during speculative decode

### FerrumTorrens (measured, 2026-11-22)

Method: sample `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`
every 1s while running the spec gate for 32 tokens (same config as A/B: text-only,
slots 384, graph on, `SPEC_K=3`, clean prompt, MTP FTW, 8 GiB card).

| Run | samples | min MiB | max MiB | mean MiB | median MiB | plateau mean (>=2500 MiB) | plateau min/max |
|---|---:|---:|---:|---:|---:|---:|---:|
| cand 3ac68c3 | 117 | 13 | 4706 | 2429.1 | 3018 | 3303.0 | 2536/4706 |
| base 98422ba | 56 | 13 | 4706 | 2420.5 | 3018 | 3308.4 | 2536/4706 |

Interpretation: no meaningful VRAM difference observed between candidate and base.
Peaks hit ~4706 MiB; steady-state plateau ~3.3 GiB in this short sampled window.
Sampling is coarse (1s, process lifetime includes load/run/unload), so treat as
operational signal, not an allocator-accurate breakdown.

**Structural layout (from code/config):**
- KV/GDN device cache: paged MHA pool + per-request GDN linear state in
  `src/infrastructure/kvcache_dev.rs` (`MhaPool::bytes()`, `StatePool::bytes()`,
  `DeviceCache::bytes() = mha + state`). `page_size=1`; KV dtype f32/bf16 selectable.
- Expert offload cache: device slot banks in `src/infrastructure/cuda_moe.rs`;
  slot bytes depend on expert shape/banks (`expert_bytes`, bank row bytes).
- Speculative draft adds MTP draft model weights/KV path; draft KV can be seeded
  full-prefix (`draft_full` / `draft_prefill`) per decision 186.
- This A/B config: `kv.num_tokens=4096`, `kv.dtype=f32`, `moe.cache_size_slots=384`,
  `text_only=true`, `max_running_requests=1`, `cuda_graph=true`.

### FreeToken (measured 2026-11-22, local checkout)

Found existing checkout: `.model-cache/bench/FreeToken` (HEAD `14119b8cbb8bd0a1e20410d5f1371f2412a6f338`,
`freetoken 0.2.1`, `torch 2.14.1+cu130`, working `.venv`). The temporary
`/tmp/opencode/FreeToken-14119b8` clone was deleted before this run.

**Command/protocol:** `scripts/freetoken_probe/spec_qualify.py arm` via
`/tmp/opencode/ft-run-with-mem.py`, one process per arm, `prlimit --as=100663296000`,
`FERRUM_PROBE_ALLOW_LOW_MEM=1` (MemAvailable ~28 GiB before run), clean prompt
`bench/prompt-clean.txt`, greedy, 128 tokens, `k=3`, `cache_slots=384`,
`expert_load=serial`, `moe_strategy=offload`, `moe_cache_auto=false`,
`graph_bs=1`, `attention_backend=auto` (resolved triton), `dtype=bf16`,
text-only multimodal disabled. nvidia-smi sampled at 1s to `*-mem.csv`.

**Caveats:** 1 rep only (not 6 interleaved), plain then spec order; not publishable
as stable ratio. This is not apples-to-apples with Ferrum harness: different
runtime/harness, different KV pool sizing behavior (FT allocated 144132 KV tokens
plain / 56160 spec vs Ferrum harness config `kv.num_tokens=4096`), different
spec integration. FT config as run: `cache_slots=384` matches Ferrum test slots,
but other memory/pool policies differ.

Raw artifacts: `/tmp/opencode/ft-apples-2026-11-22/` (`plain-r1.json`,
`spec-r1.json`, `summary.json`, `*-mem.csv`, logs).

| Arm | tok/s | wall generate s | load s | accept | draft_n / accepted | exact vs plain |
|---|---:|---:|---:|---:|---:|---:|
| plain | 23.40 | 7.040 | 52.02 | 0.0 | 0 / 0 | - |
| spec | 25.84 | 6.608 | 52.67 | 0.9596 | 99 / 95 | exact (128/128) |

Summary: spec/plain = **1.104x** (single rep), all 128 token ids exact.

**FreeToken memory (nvidia-smi 1s samples, MiB):**

| Arm | samples | min | max | mean | median | plateau mean (>=2500) | plateau min/max |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain-r1 | 66 | 13 | 7039 | 3467.0 | 2935 | 3996.7 | 2915/7039 |
| spec-r1 | 66 | 13 | 7081 | 4254.4 | 4511 | 5064.6 | 3177/7081 |

Memory is coarse process-lifetime nvidia-smi sampling; not allocator-accurate.
FT spec run shows higher plateau than plain in this single measurement, but with
different KV allocation (56160 vs 144132 tokens) and one rep this is not a clean
memory regression claim.

## Bottom Line

- The `3ac68c3` device-argmax + one-sync verify readback change is **token-identical**
  in gated spec runs and removes full `[n,vocab]` logit D2H on the captured verify path.
- **Apples-to-apples no-profile Ferrum A/B (6 reps, interleaved, base 98422ba vs cand 3ac68c3):**
  spec 13.40 vs 13.40 tok/s mean/median; verify 6144 vs 6183 ms mean. **No speed win;
  no regression observed.**
- **Non-spec plain decode in same runs:** 15.87 vs 15.80 tok/s mean, no regression signal.
- **FreeToken (local `.model-cache/bench/FreeToken`, ref 14119b8, 1 rep, slots 384, clean prompt, greedy, 128 tok, k=3):**
  plain 23.40 tok/s, spec 25.84 tok/s, **1.104x**, accept 95/99 (0.960), 128/128 token ids exact.
  Not apples-to-apples to Ferrum harness (single rep, different runtime/KV sizing: FT allocated 144132/56160 KV tokens).
- **Memory:** Ferrum cand/base nvidia-smi sampling showed no meaningful VRAM delta
  (max 4706 MiB both; plateau ~3.30 GiB). FreeToken single-rep sampling: plain max 7039 MiB /
  plateau 3997 MiB; spec max 7081 MiB / plateau 5065 MiB. Coarse and not apples-to-apples
  (different runtime/config/KV allocation).
- For a real Ferrum vs FreeToken apples-to-apples comparison: same prompt/greedy/tokens/power/
  cache/slots/KV policy, 6 interleaved reps `(A B B A A B)`, no profilers, matched FreeToken flags,
  capture device/host profile and memory separately.

## Phase S final verdict (2026-11-22, decisions 198-202)

This supersedes the 384-slot standing above. Standing: 2048 expert slots,
FTW `.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw`, clean prompt
`bench/prompt-clean.txt`, greedy, `SPEC_K=3`, `FERRUM_SPEC_TOKENS=128`,
`FERRUM_TEST_TEXT_ONLY=true`, `FERRUM_TEST_GRAPH=true`, both S3 flags
(`FERRUM_FP8_SMALL_M=1`, `FERRUM_ATTN_SMALL_M=1`) on in both arms, one
model-loading process per rep under `prlimit --as=68719476736`, order-balanced
`0,1,1,0,0,1`, six reps, all token-identical. No profiler in the A/B reps.

| step | spec tok/s (median) | plain tok/s | verify ms/step | commit ms/step |
|---|---:|---:|---:|---:|
| S2 (335fd0b) | 20.6 (stall-contaminated baseline 18.4; clean 19.1) | 25.5 | 113.8 | 3.00 |
| S3 fp8 (e8c2e56) | 23.1 | 25.5 | 95.03 | 3.4 |
| S3 + attention (20d8503) | 23.13 | 25.57 | 94.44 | 3.4 |

The S2 wall headline is not the reliable result: the baseline rep carrying an
8.50 s host stall was excluded from the commit median but kept in the spec
median. The honest wall change is +0.5 to +1.5 tok/s, inside the repo's ~5%
single-run spread; the commit cut (10.50 -> 3.00 ms/step) is the defensible
S2 result.

**CUPTI filter correction.** The 38-segment cut used for S3
(`>= 20 index_copy calls`, no split-K gemv) admitted two prefill chunks. The
exact cut is 80 `_fp8_gemm_kernel` calls + 40 copy calls + no split-K gemv +
no prefill-sized segment, giving 36 segments for 36 steps: verify span
112.38 -> 94.17 ms for the fp8 tile; attention stage1 2.917 -> 1.248 ms/step
at a fixed 10 calls/step; every other top kernel flat. This reconciles with
the phase timer's 94-95 ms/step. Filter:
`/tmp/opencode/s4-ab/cupti-reconcile.py` (not committed; recorded here).

**Instrument pass (four runs, final code, `FERRUM_SPEC_PROFILE=1`):** target
prefill 1282 ms, sequential draft prefill 439-449 ms, draft 151-159 ms over
36 steps, verify 3364-3437 ms, commit 127-155 ms, full spec wall 5.49-5.59 s
(22.9-23.3 tok/s) against plain 4.99-5.02 s (25.5-25.6). Timed work sums to
~5.37 s, so ~4 ms/step is host glue; there is no hidden GPU work. Even perfect
3/3 accept gives ~25.1 tok/s without removing the draft prefill. S6 (overlap
draft prefill) plus ~+0.1 accept/step is ~+0.5-1%; S6 is parked.

**S4 coverage gate (final, `FERRUM_SPEC_TOPN=1`):** raw over 36 steps:
position 1 34/35/35, position 2 33/36/36, position 3 27/30/30 top-1/2/3;
prefix-conditioned over 36/34/32 steps: 34/35/35, 32/34/34, 25/28/28.
Top-3 adds nothing at the weak position; prefix top-2 is 28/32 = 0.875,
below the pre-registered "near 1.0" beam gate. Beam closed.

**K=16 serving batch (decision 202, durable win).** `dispatcher_batching`,
K=16, 24 tokens/request, `FERRUM_BATCH_GRAPH=1`, six interleaved reps under
`prlimit`, all six batched token checksums `7efd79af5da267b0`:

| arm | batched tok/s (reps) | median | 384-token wall (s) |
|---|---|---:|---|
| 128-row tile (`FERRUM_FP8_SMALL_M=0`) | 95.7 / 96.5 / 95.9 | 95.9 | 4.01 / 3.98 / 4.01 |
| 16-row tile (`FERRUM_FP8_SMALL_M=1`) | 119.1 / 118.5 / 117.6 | 118.5 | 3.22 / 3.24 / 3.27 |

+23.6% aggregate decode at the serving default; serial per-rep rates were
30.6-33.5 tok/s, so the batching multiplier moved from ~3.0x to ~3.6x. The
device bit-exact gate now covers m=4 and m=16 at all four real weight shapes
(12288x2048, 2048x4096, 5120x2048, 128x256), zero mismatches on 391,680
bf16 outputs.

**K=16 attention stage1 (decision 203):** the 32-row tile's dispatch cap
went from `2..=8` to `2..=16`, no new cubin. Two order-balanced six-rep
A/Bs (second mirrored, fp8 small-M fixed on, all 12 token checksums equal):

| arm | aggregate tok/s (six reps, both runs) | median |
|---|---|---:|
| `FERRUM_ATTN_SMALL_M=0` (128-row) | 118.7 / 117.4 / 117.8 / 118.4 / 117.1 / 118.5 | 118.1 |
| `FERRUM_ATTN_SMALL_M=1` (32-row) | 121.4 / 119.4 / 120.9 / 117.9 / 119.2 / 120.6 | 120.0 |

+1.6% median (first run +2.2%, confirmation +1.1%), small but consistent;
the m=16 device numerics gate is bit-exact (0/65536 outputs). Paired CUPTI
at 3950 stage1 calls per arm: 47.90 -> 33.88 us/call (-29%); other kernels
drifted common-mode under the tracer, so the traced wall (+0.9%) is not the
headline. Logs: `/tmp/opencode/s4-ab/attn16-ab/`, `/tmp/opencode/s4-ab/attn16-ab2/`.

**Verdict:** the pre-registered full-wall stop condition fails (spec 23.13
vs plain 25.57 tok/s, ratio 0.905x); spec is parked. Phase 3 serving keeps
the measured +23.6% K=16 fp8 win and the +1.6% K=16 attention win. Raw logs: `/tmp/opencode/s3-ab/`,
`/tmp/opencode/s4-ab/instrument/`, `/tmp/opencode/s4-ab/coverage/`,
`/tmp/opencode/s4-ab/batch-ab/`, `/tmp/opencode/s4-ab/attn16-ab/` and
`/tmp/opencode/s4-ab/attn16-ab2/` (ephemeral; this section is the durable copy).
