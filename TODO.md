# FerrumTorrens -- FreeToken MVP port to Rust: TODO

Goal: a **minimal, fast, single-GPU** Rust serving engine for **one model** --
`Qwen3.6-35B-A3B-NVFP4` (MoE + hybrid GatedDeltaNet/attention) -- using FreeToken's
conversion output for fast loads and FreeToken's `offload` expert strategy. No
benchmarks, no multimodal, no runtime cache management, no multi-GPU.

- Reference code: `./FreeToken` (Apache-2.0)
- Algorithm overview: see `ALGORITHM.md`
- Paper: "FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive Execution", arXiv:2608.16157. Read section 3 (design) before starting -- it is the only concise system-level documentation.
- Performance plan and measured reference numbers: `OPTIMIZATION.md`
- History (decision log 1..210, progress narrative): `DONE.md`
- Cleanup candidates (proposed removals, not executed): `TODO-cleanup.md`

## Status (2026-11-27)

**Spec decode is re-scoped by a source/measurement audit (decision 210).** The
best historical point remains k=2 at a reported 0.955x plain full wall on one
cold prompt. The audit confirms the k=2 A/B and small-M kernel results, but
corrects the offline FreeToken numerator, the f32-versus-bf16 KV mismatch and
the S7 phase-total typo, and narrows the old capacity/fp16 conclusions.
`OPTIMIZATION.md` Phase S-next is the ordered plan. P0-P5 have landed, as
seven commits on top of `3d66502` (P2 relay, P3 off-control, P4 trace, P5
paged draft, non-pinning mode, warm-prefix draft-KV reuse, docs). P1's 6-rep
confirmation still says k=3 wins only at 512 (1.054x) and k=2/k=3 lose at 128;
static k=2 is retained, no autotuner. P5 added paged draft attention and
warm-prefix adoption: an exact re-prompt now reuses both the target prefix and
the draft KV (warm wall 44.3s -> 25.9s, acceptance 41 -> 41 in non-pinning
mode). A benchmark-only `[moe] device_staging = false` skips the ~17 GiB
pinned host banks so the model loads under this sandbox's memory pressure;
those numbers are comparable only to other non-pinning runs.
Pinned single-rep numbers (2026-11-27, bf16 KV, 2048 slots, clean prompt):
128 out plain 5.23s / spec k=2 5.84s / k=3 5.74s (spec loses); 512 out plain
16.41s / k=2 16.96s (0.97x) / k=3 16.04s (1.02x). Captured plain is ~4-5%
faster (4.99s / 16.17s), but captured spec still OOMs at load
(TODO-cleanup A7). Next: confirm the 128-token prefill-split cost with an
order-balanced A/B, the 2k/8k draft-attention screen, and P6 batched spec.

### Historical status (2026-11-22; detail in `DONE.md`)

**S3 bundle landed; the full wall still loses (2026-11-22, decisions
199-203).** S2 fused the GDN commit replay and trimmed the refresh head
(commit 10.50 -> 3.00 ms/step, decision 198; the quoted spec 18.4 -> 20.6
tok/s wall headline was stall-contaminated -- the honest change is +0.5 to
+1.5 tok/s, inside noise). S3 added a second `fp8_gemm_small_m` cubin with
`BLOCK_M = 16` for `2 <= M <= 8`: verify 113.75 -> 95.03 ms/step, spec 20.5
-> 23.1 tok/s at flat 25.5 plain in a token-exact 6-rep A/B, ratio 0.804x ->
0.906x (decision 199). The follow-on adds `BLOCK_N = 32` stage1 cubins for
the m=4 verify attention: verify 96.24 -> 94.44 ms/step, spec 22.9 -> 23.13
tok/s, token-exact n=6 (decision 200). CUPTI now uses the exact 36-step cut:
verify span 112.38 -> 94.17 ms, attention stage1 2.917 -> 1.248 ms/step,
every other top kernel flat; the old 38-segment numbers were diluted by two
prefill chunks. The grouped `_nvfp4_gemv` sweep found no win. S4's coverage
probe closed with prefix-conditional top-2 28/32 = 0.875 at the weak
position, so the beam stays closed. The instrument pass located the rest of
the deficit in a 441 ms sequential draft prefill: even perfect accept
without S6 gives ~25.1 vs plain 25.5 tok/s; S6 plus ~+0.1 accept is only
~+1%, so S6 was parked then (decision 201); it later landed as decision 205.
The durable serving follow-on landed:
the 16-row fp8 tile took K=16 batch decode 95.9 -> 118.5 tok/s (+23.6%),
and the 32-row attention tile added 118.1 -> 120.0 (+1.6%) over two
token-identical six-rep A/Bs (decisions 202-203). Spec is parked. Vision
encode staging landed (decision 204): a pinned-source async DMA per weight
cut steady-state encode 490.6 -> 194.1 ms median (2.53x) over two mirrored
order-balanced six-rep A/Bs, token-identical to the host oracle. S6 landed
(decision 205): the prompt's draft pass stops after qkv/KV store, cutting the
draft prefill timer 440 -> 2 ms; the sync moves into the first spec steps, so
the honest full-wall win is 5.52 -> 5.40 s median (spec 23.2 -> 23.65 tok/s,
+2.2%, 6/6, token-identical in all 12 reps). Spec still loses to plain 25.6
and stays parked. k=2 is now the default (decision 206): two mirrored six-rep
A/Bs moved spec 23.85 -> 24.45 tok/s median (5.37 -> 5.235 s, 12/12 paired
wins), still below plain 25.6. Prefill hit-D2D was prototyped and reverted:
both gate engines are cold at prefill entry, so all 10240 rows are misses and
there is nothing to gather (decision 207). The shared pool (item 9) is closed
too: its router-gate half already landed (decision 193) and the slot half would
force 1792 target slots, which measured 23.75 vs 24.45 tok/s at 2048 (decision
208). The NVFP4/1024 capacity control also failed (20.71 vs 24.45 tok/s), so
the fp16 draft was never built (decision 209). At that point every old Phase S
lever was closed and spec was parked. Current spec work is Phase S-next above;
current non-spec open work is autotune hygiene and M8.3.

**Spec standing re-measured and re-scoped (2026-11-22, analysis only, no
code).** The device-argmax verify readback (`3ac68c3`) is token-identical and
wall-flat in a 6-rep interleaved A/B against `98422ba` (spec 13.40 vs 13.40
tok/s mean/median, plain 15.87 vs 15.80). The bench/profile session also
showed the harness's 384-slot standing starves the expert cache (verify
175.1 ms/step, 93% of phase ms; prefill 2.6 s on the chunked path below the
512-slot prefill-overlap threshold) and that its host profile sampled the
plain phase only, so the verify step is still unattributed. FreeToken at the
same nominal slots: plain 23.40, spec 25.84 tok/s (1.104x, decode-window
convention, single rep, accept 0.960). The timeline, break-even arithmetic and
the ordered plan (re-pin the slot standing, instrument the verify step, fuse
the GDN commit, accept polish) are in `OPTIMIZATION.md` ("Speculative
standing" and Phase S); `SPEC_FREETOKEN_QWEN3_5.md` is corrected for the MTP
FTW, the argmax verify path and the closed accept-rate gap.

**Cleanup pass landed (decisions 178-181).** `TODO-cleanup.md` batches A, B
(B1/B2/B5), C, D, F and G are done: dead cudarc/helper code and
`infrastructure/torch.rs` (now `device.rs`), the obsolete dev probes, the
M7.2 example and churn/R16/decode-steps scripts, three completed plans, the
progress-bar/extra-codec dependency weight, the stale code-map and autotune
docs, and the rejected bf16-shared-expert, PF-segments and ablation arms are
gone. B1 dropped 2 cubins (69 -> 67) and kept the canonical trajectory and
kernel oracle green. `FT_LOGIT_TRACE` was promoted into the `OPTIMIZATION.md`
instrument list; `autotune_min.py` and the candle plan stay for the open
autotune work. Batch E (the local FreeToken checkout and its caches) is
skipped by request, and B3/B4/B7 stay as live A/B levers. The open perf items
below are unchanged.

**Spec: full-history drafting fixes accept; batched device reads cut host sync
(decisions 186-187).** Accept is 94/102 = 0.92 at k=3, token-exact. Decision
187 batched the per-row `to_host_f32` calls in the new prefill/draft paths and
the captured verify's logit readback (one device sync each instead of one per
row). Two controlled reps put spec at 21.4-21.5 tok/s vs 23.3-25.3 plain: a
small improvement with run-order noise, still below break-even. Host profiling
shows the ~1.5 s outside the step timers is prefill, not per-step overhead; a
spec step's 127 ms is ~64 ms GPU sync + ~44 ms `cuGraphLaunch` CPU + ~7 ms all
other host work. The remaining levers are prefill draft cost, verify GPU time
and graph-launch node count -- not host readback. See `DONE.md` 186-187.
The device hidden relay was token-exact but wall-flat and was reverted; see
`OPTIMIZATION.md` closed levers. The verify MoE hand-off now accumulates too
(decision 194, -48 nodes/verify step, no wall win claimed). The 4-row shared
expert was then tried as a multi-row NVFP4 kernel: bit-exact, token-exact,
fewer graph nodes, but +422.5 ms kernel time and a wall regression, so it was
reverted and recorded as a no-go. The device-argmax + one-sync readback then
landed (`3ac68c3`) and measured flat; the open verify levers and the standing
question are re-scoped in `OPTIMIZATION.md` Phase S (2026-11-22), not here.

**Phase S0 complete (2026-11-22, decision 195); S1 next.** The 2048-slot
standing is declared (user decision): the slot sweep {512, 1024, 2048} was
token-exact but verify fell 175 -> 133 -> 116 ms/step while plain sped up too,
so the spec ratio never improved monotonically. Six interleaved reps at 2048:
plain 25.7, spec 20.05 tok/s full-wall (0.78x), verify 113.9 ms/step, accept
2.53/step. FreeToken's matched spec arm cannot load at 2048 (the extra 1 GiB
draft bank OOMs beside a 2048-slot expert cache); its 1024 pair is 1.202x at
accept 0.960 and is the recorded bracket, with FT plain at 2048 at 36.66 tok/s
(~4% ahead of our decode-window plain). The exchange did not flip sign. Next
is S1 (CUPTI + spec-first host profile of the verify step), then S2 (fuse the
GDN commit replay). Full numbers in `OPTIMIZATION.md` ("S0 re-pinned
standing") and `DONE.md` 195. No engine code changed in S0; the only harness
change was a `--memory-ratio` flag in `scripts/freetoken_probe/spec_qualify.py`.

**Plain decode: six Phase 2 node cuts landed (decisions 188-193).** The GDN
router is now one bf16 GEMM (-60 nodes/step, 188), both GDN state paths are
addressed by device slot inside their kernels (189, 190, -60 each), the MoE
staging copies and the q/gate de-interleave are fused into their following ops
(191, -60), the routed-result copy is folded into the shared-expert add on
decode (192, -40), and the MoE router reads bf16 operands straight into f32
logits instead of casting both (-40, 193). All six are bit-exact on device tests
and token-identical over interleaved A/B runs; together 1289.5 -> 969.5
kernels/step. 188-189 had clean 3/3 wall sweeps; 190-193 cut nodes with the
wall effect inside the noise (kept on node delta + device-busy reduction, never
claimed as speed wins). This is the plain-decode pivot after the spec work; the
remaining glue (~200 nodes) is the next lever. See `DONE.md` 188-193.

**Decode is attributed; the open perf work is the three-phase plan in
`OPTIMIZATION.md`.** Canonical standing (RTX 5060 Laptop, clean 442-token
prompt `bench/prompt-clean.txt`, greedy, 50 W cap, captured):

| metric | FerrumTorrens | FreeToken 0.2.1 | standing |
|---|---:|---:|---|
| bs=1 decode | 35.7-36.5 tok/s (27.5-29.4 ms span) | 36.3-43.4 (22.9-23.4 ms span) | **~1.0-1.2x behind** |
| prefill pp @517 / @2057 | 401 / 958 tok/s | 366 / 725 | **1.10x / 1.32x ahead** |
| K=4 aggregate / serial | 26.2 / 16.6 tok/s | 25.2 / 11.7 | **1.04x / 1.42x ahead** |

The bs=1 decode gap is now accounted as **copy 12.6 + compute 10.7 +
inter-node idle 4.1 ms** (decisions 169/171/172). The copy is link-bound
(143 vs 127 us/miss, both at 90-97% of the pinned PCIe rate) and the shared
expert's 12 ms of "busy" is starvation *inside* the copy window, so neither is
the lever. Our non-copy compute is at FreeToken parity (10.7 vs 10.3 ms, heavy
GEMVs ahead at 7.45 vs 7.89); the gap is **2069 kernels/step vs ~800**, 1297 of
ours elementwise glue costing ~1.4 us of dead time per node. The plan -- Phase 0
measurement, Phase 1 the copy (closed as link-bound), Phase 2 the node-count
bundle, Phase 3 serving/batching -- is in `OPTIMIZATION.md`.

Just completed: Phase 2's first item, the `_ensure_experts` argmin rewrite
(decision 171): CUPTI A/B with identical token ids moved it 1.66 -> 0.36
ms/step, union busy -1.3 ms, span 29.4 -> 27.5 ms, tg 33.6 -> 36.1 (+7.4%). Then
the Phase 1/2 re-measurement (decision 172) closed the copy as link-bound
(<=1 ms left; request width, cache hints and CTA shape all measure within noise
at ~13 GB/s) and re-scoped the tail from "launch geometry" to **node count**:
2069 kernels/step vs FreeToken's ~800, 1297 of them elementwise glue, and 4.1 ms
of union idle in ~1.4 us inter-node gaps. The step now accounts as copy 12.6 +
compute 10.7 + idle 4.1, with our compute at FreeToken parity (10.3). The
node-count bundle is nine cuts in: row-major views are not materialized
(decision 173), the GDN tail and the q/k norms are fused cubins (decisions 174,
176), constant weights are widened once at load (decision 175), the GDN router
is one bf16 GEMM (decision 188), both GDN state paths are addressed by device
slot inside their kernels (recurrent 189, conv 190), the MoE staging copies and
the q/gate de-interleave fuse into their following ops (191), and the routed
result copy folds into the shared-expert add (192), and the MoE router GEMMs
bf16 operands into f32 logits (193). Together
**2069 -> 969.5 kernels/step** (idle last measured at 2.65 ms after decision
176; each later cut removed nodes with no wall change resolved), all with
bit-identical trajectories. Next: the glue that is left -- the remaining
`_cast_bf16_f32`, `_unary`, `_scalar`, `_col_mul` and `_binary` nodes and the GDN
block's `add_rmsnorm` chain -- each gated on CUPTI idle + kernel count. After
that the bs=1 ceiling is reached (copy 12.6 + compute 10.7 vs FreeToken's 12.4
+ 10.3) and Phase 3 batching is the only
lever with headroom. Phase 3's serving point is now set (decision 182): default
K=16 with a 16384-token KV pool, gated by a K-way captured-vs-eager token equality
test and a default-config load gate. The spec re-measure is unblocked and measured
(decision 184): captured verify is token-exact, but k=3 is 0.59x of plain at
2048 slots, far behind FreeToken's 1.06x.

### Open work

1. **The decode plan -- DONE (decision 182).** Phases 0-2 are closed (copy
   link-bound, the tail ground from 2069 to 969.5 kernels/step by decisions
   188-193) and Phase 3's serving point is set from the decision-177 K sweep:
   default `max_running_requests
   = 16`, KV pool 16384 tokens, plus a K-way captured-vs-eager token gate and a
   default-config load gate. K=32 stays off (the expert-cache cliff).
2. **Spec decode, Phase S-next -- audit complete, bounded work open
   (decision 210).** Decisions 195-209 completed the old Phase S experiments;
   their results and negative probes are archived in `OPTIMIZATION.md` and
   `DONE.md`. The current ordered work is:
   - [x] P0a FreeToken summarizer: N-1 throughput, verify-step/per-step
         metrics, config-mismatch rejection across and within arms.
   - [x] P0b spec harness: KV dtype/token knobs, parsed-config and resolved-slot
         printing, updated run instructions.
   - [x] P0c synchronized timeline: one `Instant` clock through `run_batch`
         reports sample/decode/wall and per-step p50/p90 under
         `FERRUM_SPEC_PROFILE`; FreeToken probe artifacts default to the
         durable, gitignored `bench/results/`.
   - [x] P0d host-vs-device MTP draft oracle (decision 212): shared-path
         hidden/token, routed-bank and real-row routed-kernel gates in
         `tests/draft_host_oracle.rs`, all passing. It found and fixed the
         dropped draft shared expert (`MoEDeviceGroup::accumulate`).
   - [x] P1 baseline + confirmation done (2026-11-27): screening plus
         6-rep order-balanced confirmation (k=2,k=3,k=4 at 128/512). Result:
         k=2 and k=3 both lose at 128 (0.92-0.93x); k=3 wins at 512 (1.054x,
         32.0 vs 30.4 tok/s), k=2 (0.985x) and k=4 (0.980x) lose. k=1 never
         beats k=2, so retain static k=2 and record the negative (no
         autotuner). Workload-dependent winner (k=3 only at 512) justifies P3's
         dynamic control. Captured-graph spec OOMs (TODO-cleanup A7).
   - [x] P2 install the last-prompt-row draft relay (2026-11-27): `draft_prefill`
         now returns `Option<Relay>`; generation installs it as `session.spec`,
         so the first speculative step starts with `state.first` and skips the
         one-row target seed and the extra first draft forward. Cheap two-pass:
         `draft_seed_kv` for every row plus one full draft row on the last label.
         Token-equality gate passes (k=2, 128 outputs). Unit test
         `a_relay_with_a_first_draft_skips_the_seed_and_uses_it` proves the
         relay path is taken.
   - [x] P3 speculation-off control (2026-11-27): per-request EMA
         controller (plain ms/token baseline vs spec ms/committed-token), bad
         streak (default 3) with hysteresis (default 0.1) and cooldown (default
         5 steps). Disables speculation when spec stops paying; no rollback,
         next step takes plain decode. Knobs via FERRUM_SPEC_HYSTERESIS,
         FERRUM_SPEC_BAD_STREAK, FERRUM_SPEC_COOLDOWN,
         FERRUM_SPEC_PLAIN_BASELINE_MS. Unit tests pass; gated token-equality
         gate could not run (host memory pressure) but logic is unchanged on the
         happy path (spec runs normally when not disabled).
   - [~] P4 trace infra added (FERRUM_DRAFT_EXPERT_TRACE logs unique draft
         experts per MoE call on the draft port). The D=0/32/64/128/256
         residency screen is still open.
   - [x] P5 paged draft attention (FERRUM_SPEC_DRAFT_PAGED, default on;
         positions relative to chain_base; f32 KV falls back to gather). Draft
         oracle deltas match the gathered path exactly, so it is numerically
         pinned.
   - [x] P5 warm-prefix reuse: the final prefill leaves the last prompt token
         for the completing step, so the commit stores a GDN snapshot at
         `prompt_len - 1` and `open_cache` can adopt an exact re-prompt. Draft-KV
         reuse (`draft_prefix_covers` + tracked `draft_prompt`) then keeps
         `draft_full`, and the chunk boundary seeds the next prompt token so no
         row is missing. Non-pinning k=2, 64 out: warm prefill target
         18.6s -> 0.57s, wall 44.3s -> 25.9s, acceptance 41 -> 41 (19 without
         reuse). The required extra prefill step is a possible ~5% cost at 128
         cold outputs; needs an order-balanced A/B.
   - [ ] P6 batched speculation (separate throughput project).
   - [ ] 2k/8k prompt screen for paged draft attention.
   Documentation completed in the same review: `SPEC_FREETOKEN_QWEN3_5.md`
   rewritten for the current code, `OPTIMIZATION.md` given the audit, ordered
   protocol and PP/PG recommendations, and the old benchmark report marked
   historical. P0a/P0b landed with it, and P0c's synchronized timeline and
   durable probe output path landed on 2026-11-27; P0d's draft oracles also
   landed that day (decision 212) and fixed the draft's dropped shared
   expert. P1 onward are measurements.
3. **Vision encode staging -- DONE (decision 204):** pinned async DMA per
   weight, 490.6 -> 194.1 ms encode (2.53x); details in `DONE.md`.
4. **Autotune hygiene.** Kernel tiles are hand-picked and compiled to cubins
   by `python/ferrum_kernel/aot.py` in the `kernels` Nix derivation; there is
   no automated tile sweep in the build. Sweep any *new* kernel by hand before
   trusting a tile. A torch-free autotune is open: `autotune_min.py` proves the
   measurement path needs no torch, but the kernel wrappers still import it at
   module scope, so a real sweep needs those wrappers split or a Rust harness
   over the cubins (decision 178).
5. **M8.3** -- a second architecture, only on real demand (section 6c).
6. **Spec: fp16 draft banks -- CLOSED for the measured workload
   (decisions 209-210).** The NVFP4-draft/1024 control lost 6.18 s / 20.71
   tok/s against 5.235 s / 24.45 at 2048, token-exact in all 12 reps. It is a
   conservative capacity bound, not an exact dtype-memory match. The narrower
   closure is that k=2 perfect accept can remove at most one of 44 steps,
   while even S9's 256-slot loss cost more wall in the reported runs and
   native fp16 costs more slots again. No converter or dense-path work was
   done; do not generalize this to other drafts or trajectories.
7. **Spec: fewer verify rows (k=2) -- DONE (decision 206).** Two mirrored
   token-exact six-rep A/Bs: 5.37 -> 5.235 s median, 23.85 -> 24.45 tok/s,
   12/12 paired wins; the 4 -> 3 row verify cut verify 93.3 -> 73.3 ms/step.
   Default `num_steps` is 2. A confidence-triggered stop stays closed unless a
   later arm needs it.
8. **Spec: prefill hit-D2D at 2048 slots -- CLOSED, no win (decision 207).**
   The ~20% resident estimate came from decode routes, not prefill: with a host
   LRU snapshot at prefill entry, both gate engines are cold after capture's
   reset, so all 10240 prefill rows are misses. The prototype (resident slots
   keep their LRU slot, misses go to the double buffer) was token-exact but
   flat-to-slower: index_copy prefill 1778 ms, batched-DMA 1284 ms against the
   1281 ms whole-layer stream; the 128-token wall was 5.29 vs 5.235 s in one
   rep, with no mechanism for a win. Reverted; `moe_prefill_hit_d2d` stays out
   of MVP scope (section 2).
9. **Shared draft/target slot pool + checkpoint-dtype router gate -- CLOSED
   (decision 208).** The gate half already landed in decision 193. The shared
   pool halves the two 256-slot bank allocations by reserving draft slots in
   the target bank, which leaves the target with 1792 slots: in a mirrored
   six-rep token-exact A/B that cost 23.75 vs 24.45 tok/s (5.39 vs 5.235 s
   median) and verify 3363-3380 vs 3218-3234 ms/44 steps. It also cannot hold
   an fp16 draft bank, so no combination remains. No code kept.

Everything completed through 2026-11-16 (the R1-R24 campaign, M7/M8/M9, and the
queued items not listed above) is recorded in `DONE.md`; the old status
narratives were compacted out of this file in the same pass that retired the
1500-line `OPTIMIZATION.md` (decision 170).

## 1. Reference model

Target checkpoint: `nvidia/Qwen3.6-35B-A3B-NVFP4` (HF `model_type=qwen3_5_moe`, arch
`Qwen3_5MoeForCausalLM` text-only, or the equal-text-tower `...ForConditionalGeneration`
with `--text-model-only`). Known-good bf16/Fp8 siblings: `Qwen/Qwen3.6-35B-A3B`,
`-FP8`, `Qwen/Qwen3.5-35B-A3B`.

| Config field | Value |
|---|---|
| hidden_size | 2048 |
| layers | 40 (30 GDN + 10 full attention; `layer_types` array, full at ids 3,7,...,39) |
| full attention | 16 q heads, 2 kv heads, head_dim 256, partial-rope 64/256, theta 1e7, per-head sigmoid output gate, Gemma q/k norm, no bias |
| GDN | 16 k-heads, 32 v-heads, dims 128/128, `linear_conv_kernel_dim=4`, sigmoid beta, log-swish decay, GatedRMSNorm, `mamba_ssm_dtype=float32` (fp32 recurrent state) |
| MoE | 256 routed experts, top-8 per token + 1 shared expert (silu gate), moe_intermediate 512, shared intermediate 512, norm_topk_prob=true, every layer is MoE |
| vocab | 248320, untied embeddings, lm_head NVFP4; eos/bos 248044 |
| pos | `max_position_embeddings` 262144 |
| quant (NVFP4) | routing weights bf16 (dequantized at convert); attention/GDN linear FP8; experts = e2m1 packed + fp16 row-globals (g16); shared expert + lm_head NVFP4; **`kv_cache_quant_algo=FP8`** |
| weights path | `/nix/store/mpwkgysbh8dyxz8jlrwkhzcsp01v6my3-qwen3.6-35b-a3b-nvfp4` (HF shards, pre-conversion) |

## 2. MVP scope

### In scope (hard requirements)

- `moe_strategy = "offload"` (experts on host, GPU LRU slot cache, misses streamed over PCIe), `expert_load = "serial"`.
- `attention_backend = "fi"` semantics: paged GQA attention, page_size=1, kv layout NHD, rope applied outside attention.
- `cache_type = "hybrid_radix"` semantics: radix prefix cache + GDN state reuse (see optional note), `page_size = 1`.
- Text-only. Never build vision towers; reject image inputs.
- Single GPU, single process, in-process tokenizer (no ZMQ/tokenizer worker split).
- Explicit sizing in a config file. **No `memory_ratio`**; the one auto planner is
  `moe.cache_size_slots = "auto"` (item 12, decision 90), which takes the free
  VRAM after the tower and KV pool as the cache budget.
- All dense compute via the cudarc tensor runtime (decision 132); the NVFP4
  expert kernels and their staging/attention peers are the hand-written Triton
  kernels (decision 2). No build-time `nvcc`/fatbin step and no runtime JIT.
- Prefill: chunked (default budget 8192), strict prefill-priority scheduling.
- Decode: one step per token; one CUDA graph per batch size (`1`, `2`, `4`,
  `max_running`) when `cuda_graph = true`, eager otherwise (decision 134).
- Sampling: temperature / top_k / top_p / greedy (argmax) only. EOS + stop-strings + max-tokens.
- OpenAI-compatible HTTP API (the whole MVP surface; Anthropic is out, decision 38).
- Function/tool calling on `/v1/chat/completions` (request `tools`, streamed
  `tool_calls`, `role: "tool"` results) so agentic clients (opencode) can drive
  the model (decision 74).
- Reuse FreeToken's one-time `ft checkpoint` conversion to FTW (+ aligned 4096 shards), then read it with `O_DIRECT` pread. Do **not** write our own converter in v0.

### Out of scope (explicitly deferred, will not be implemented in MVP)

- Benchmarks (`benchbw`, `bench_profile`, `benchmark/` packages).
- MoE strategies `fused`, `cpu`, `hybrid`; `moe_cpu_layers`, `moe_cpu_threads`, `moe_hybrid_max_fetch`, `moe_prefill_hit_d2d` (needs `cudaMemcpyBatchAsync`/CUDA>=13).
- `moe_cache_auto`, `memory_ratio`, `num_token_override` auto-planning, `kv_reserve_tokens` planning.
- Runtime cache rebuild (`POST /v1/cache/rebuild`), control API, request ring, stats daemon.
- Multimodal (`mm/`), mRoPE, image/media handling.
- Tensor parallelism / distributed / PyNCCL / ZMQ IPC.
- DSV4 / SWA / DSA / MLA / QSA / BSA attention families (full-attention GQA only).
- Reasoning parsers (reasoning is optional for opencode; tool calling is in scope, decision 74).
- Daemon, proxy, shell/TUI, `ft ctl`, accounting, log ring.

## 3. Repo/crate layout (target, clean architecture / hexagonal / DDD)

Everything below is **model-independent** except `src/models/` and the registry
entry in `application/registry.rs`. The MoE offload cache, streaming, FTW loader,
KV/radix, scheduler, sampling, tokenizer and server are core engine; a new
supported model adds one `src/models/<arch>/` module and a registry entry, never
forks the engine.

```
ferrum-torrens/
  Cargo.toml                      # `cudarc` feature gates the CUDA runtime
  src/
    main.rs                     # CLI: serve, params
    bin/convert.rs              # CPU-only HF -> FTW converter
    config.rs                   # TOML config -> typed structs (see §4); no model fields
    domain/                     # DDD core: no CUDA, no IO; ports are traits
      model.rs                  # MODEL trait + ModelParams (num_layers/experts/H/I...)
      weights.rs                # TensorDesc, QuantFormat enum, WeightsReader port
      tokenizer.rs              # Tokenizer port (buf -> ids, ids -> text, templates)
      kvcache.rs                # RadixIndex, page table, linear-state pool (pure bookkeeping)
      expert_cache.rs           # LRU slot machine, copy plan, streaming rules (pure logic)
      scheduler.rs              # Request, batch, stop rules, prefill/decode policy types
      sampling.rs               # SamplingParams + greedy/top_k/top_p semantics
    models/                     # MODEL-SPECIFIC: one module per supported arch
      qwen3_6/                  # Qwen3_5Moe text tower:
        config.rs               #   parse checkpoint text_config
        weights.rs              #   tensor-name scheme -> (layer, expert, part)
        forward.rs              #   scalar CPU reference: the golden oracle (decision 12)
        load_cudarc.rs          #   dense tower load into cudarc tensors
        forward_cudarc.rs       #   cudarc forward: the serving path (feature = "cudarc")
    application/                # use-cases orchestrating domain ports
      registry.rs               # FTW dir config.json architectures[0] -> ModelFactory
      engine.rs                 # load weights, schedule_next_batch, run_forward
      generation.rs             # step advancement, completion, abort draining
      run_experts.rs            # generic MoE block: router output + cache -> grouped GEMM
    infrastructure/             # adapters implement the domain ports
      ftw.rs                    # FreeTokenWeight index parser + mmap reader (generic)
      banks.rs                  # per-layer expert host banks (pinned; QuantFormat-driven)
      device.rs                 # device resolution (CPU/CUDA) over the driver probe
      cuda_driver.rs            # hand-rolled libcuda FFI: load cubins, launch, copy
      cudarc.rs                 # tensor runtime: buffers, cuBLAS GEMM, committed cubins
      kernel_abi.rs             # the cubin ABI manifest, argument packing
      cuda_moe.rs               # NVFP4 expert cache + grouped GEMV/driver-API adapter
      kvcache_dev.rs            # mha_pool + gdn state slabs + the DeviceCache port impl
      http/                     # axum routes, SSE, chat template, generation
      tokenizers_hf.rs          # HF `tokenizers` crate + minijinja chat template
  build.rs                      # stages the cubins into OUT_DIR
  python/
    ferrum_kernel/               # Triton kernel ports, AOT-compiled to cubins
      nvfp4_moe.py              #   grouped MoE GEMM/GEMV + silu-mul + reduce
      selftest.py               #   torch reference + CPU interpreter gate
      compile_check.py          #   sm_120 compile check, no GPU needed
```

Superseded by decision 2: the `build.rs` + `sources/csrc/` nvcc fatbin step,
`infrastructure/gpu.rs` and `infrastructure/kernels/mod.rs` (FFI to a hand-built
`libferrum_kernels`). `cudarc.rs` + `cuda_moe.rs` take their place.
`moe_offload.rs` is folded into `cuda_moe.rs` + `run_experts.rs`. `build.rs`
only stages the Nix-built cubins (decision 132).

Model boundary contract:
- `ModelParams` (from FTW `meta` + checkpoint config) is what the engine uses to
  size everything: `num_layers`, `num_experts`, `moe_intermediate_size`,
  `hidden_size`, `expert_slot_bytes` (QuantFormat-dependent), KV layout
  (full-attention layers only for hybrid GDN/attention archs).
- The engine drives `run_forward` via the `Model` trait. The MoE block is split:
  the model computes the router and top-k ids; `run_experts` (application) owns
  `ensure -> stream misses -> grouped GEMM -> weighted sum`. A different MoE
  model therefore reuses the whole cache/streaming path unchanged.
- The FTW reader is generic; `models/<arch>/weights.rs` teaches it the tensor
  names. Registry keys on the FTW dir's copied `config.json` (`architectures[0]`;
  the FTW index meta carries no arch label).

## 4. Config file (TOML) -- draft schema

```toml
# ferrum.toml
[serve]
host = "127.0.0.1"
port = 1919
served_model_name = "Qwen3.6-35B-A3B-NVFP4"

[model]
path = "/mnt/models/Qwen3.6-35B-A3B-NVFP4.ftw"   # FTW dir (converted, one-time)
device = "auto"                               # auto | cpu | cuda
gpu = 0                                       # cuda device / OG nvidia-smi index
max_seq_len = 65536                              # explicit, no memory_ratio
max_prefill_length = 8192                        # chunked-prefill token budget
max_running_requests = 16
max_output_tokens = 32768
page_size = 1
cache_type = "hybrid_radix"                      # radix prefix cache (+GDN reuse)
attention_backend = "fi"                         # paged GQA, NHD, page 1

[moe]
strategy = "offload"
expert_load = "serial"
cache_size_slots = "auto"                        # "auto" sizes from free VRAM; or an int
                                                 # >= 256 (one layer); >= 512 enables prefill overlap
prefill_overlap = true                           # two-buffer streaming (needs >= 2*num_experts)
device_staging = true                            # false: no pinned host banks; misses read the FTW
cache_policy = "lru"

[kv]
num_pages = 16384                                # tokens (page_size=1); or num_tokens
# num_tokens = 65536                             # alternative, mutually exclusive

[sampling]
temperature = 0.0
top_k = -1
top_p = 1.0
```

Sizing notes (NVFP4): one routed-expert slot = `2I(H/2+H/16+2) + H(I/2+I/16+2)` bytes with
H=2048, I=512 -> **~1.69 MiB/slot**. All 256x40 experts = ~17.3 GiB host RAM. A 256-slot
cache = ~0.43 GiB, 512 slots = ~0.87 GiB. Use `cache_size_slots >= 2*num_experts` to keep the
prefill double-buffer path active.

## 5. Feature checklist

Legend: **P0** first runnable pipeline. **P1** performance must-haves. **[opt]** intended but undecided / optional.

### Conversion (one-time, Rust)

- [x] **standalone HF -> FTW converter -- DONE (decision 137).** `ferrum-torrens-convert` is CPU-only and byte-identical to the reference FTW; it needs no FreeToken checkout, torch or GPU. See `DONE.md` 137.

### Weights / model load

- [x] P1 **dense weight load path -- DONE (2026-10-16), decision 72.** The FTW
  reader is `pread` with `O_DIRECT` (buffered fallback): the 3.35 GiB dense cold
  read drops from 13.6 s (mmap page-in) to 2.06 s (disk-bound), warm is a wash,
  and the page cache is not polluted. Zero-copy mmap and an O_DIRECT-dense /
  mmap-expert hybrid are recorded as experiments in section 8.

### MoE offload cache

- [x] P0 **prefill whole-layer streaming + overlap (item 8 slice 2) -- DONE (2026-10-15), decision 67.** A prefill-shaped step with the overlap harness enabled and `cache_size_slots >= 2*num_experts` streams each layer whole into one of two half-cache buffers, with layer `l+1`'s copy on a non-blocking copy stream overlapping layer `l`'s GEMV; the `Residency` enum (`Decode`/`Prefill`) resets the borrowed-slot tables on the transition. Off (or below `2*num_experts`) keeps slice 1's chunked LRU. Gated by `a_whole_layer_prefill_overlap_matches_the_host_plan`.

### KV cache + radix

- [x] P2 **hybrid_radix domain core + device primitive -- DONE (2026-10-16), decision 68.** `HybridRadixIndex` in `domain/kvcache.rs` (dual `full_ref`/`mamba_ref` counts, tombstones, `full_ref >= mamba_ref`, deepest-live-snapshot `match_prefix`, `split_at` keeps the snapshot on the suffix, `evict_mamba` counts snapshots / `evict_full` counts tokens, donate-not-copy as a caller-owned-slot contract) plus `RadixNode.mamba_value/mamba_refcount` and `LinearStateSlabs::copy_slot` (COW donate/restore). 17 unit tests + a gated device test.
- [x] **hybrid_radix wiring -- DONE (2026-10-16), decision 69.** `DeviceCache` owns the tree and drives both boundaries: `begin` allocates a live slot, `adopt_prefix` matches the prompt, COWs the snapshot into the live slot (`copy_slot`) and repoints the request at the tree's canonical KV pages; `commit(finished=false)` snapshots the prompt-end state and locks the node; `commit(finished=true)` donates the live slot zero-copy and clears the request. Pressure drives eviction: `reserve` reclaims parent pages via `evict_full`; snapshot allocation reclaims GDN slots via `evict_mamba`. The page and state pools are independent, so no partitioning is needed. The generation loop opens each request with `open_cache` (adopt over `ids[..len-1]`), commits the prompt after the prefill forward, and commits the whole sequence at finish. Domain + device + generation tests green.
- [x] **hybrid_radix cross-request reuse gate -- DONE (2026-10-16), decision 70.** Gated `tests/kvcache_cross_request_reuse.rs` drives the real checkpoint through commit-prompt-end, cross-request `adopt_prefix`, COW state restore and repointed pages, then matches the adopted step's last-token logits to a cold re-feed (reused 7 of 10 tokens, `2.4e-6` of scale).
- [x] **chunked prefill + mid-prefill snapshots -- DONE (2026-10-16), decision 71.** The generation loop feeds the prompt in `max_prefill_length` chunks: a non-final chunk runs `Engine::run_prefill_cached` (no sample, no RNG draw), `commit(finished=false)` snapshots the boundary, and the request re-queues; only the final chunk samples. `open_cache` realigns `Req.prefilled` to `cache.cached()` after adoption. Mid-prompt prefixes are now reusable.

### Server (axum recommended)

- [x] P0 **tool calling on `/v1/chat/completions` -- DONE (2026-10-19), decisions 74, 105.** Accepts `tools`/`tool_choice`/`parallel_tool_calls`, renders them through the checkpoint's chat template (minijinja `json` feature), parses the `<tool_call>` dialect (`infrastructure/tool_call.rs`), returns a `tool_calls` message or streams `tool_calls` deltas with `finish_reason: "tool_calls"`, and accepts `role: "tool"` result turns.
- [x] [opt] **`/v1/responses` -- DONE (2026-10-19), decision 109.** Stateless subset for Codex: `input` string/items (`message`, `function_call`, `function_call_output`), `instructions`, flattened `tools`, `tool_choice`, `max_output_tokens`; renders through the same chat template and `parse_tool_calls`, answers `message`/`function_call` output items and streams `response.created`/`output_text.delta`/`function_call_arguments.delta`/`response.completed`. `store`/`previous_response_id`/`text`/`reasoning`/`metadata` accepted and ignored (no state, reasoning out of scope).
- Anthropic `/v1/messages` is out of the MVP (decision 38).

### Hygiene

- [x] P1 **single-request throughput smoke -- DONE (2026-10-16), decision 73.** Gated `tests/throughput_smoke.rs` prints llama.cpp-style pp/tg with the serving config. Measured on the RTX 5060 Laptop: pp ~34.4 tok/s, tg ~0.9 tok/s -- well under the paper target and ~28x under the measured 13.4 GB/s H2D ceiling, so decode throughput is an open gap (section 8 backlog).

## 6. Milestones

- **M1a vertical slice (shape, not numbers)** -- DONE: FTW load -> greedy
  non-stream `/v1/completions` returns a finite in-vocab token, via the scalar
  CPU reference. Wrong numbers, ~127 s/step (decisions 13, 14).
- **M1b correct completion** -- DONE (2026-10-02): the libtorch tower emits
  id 11751 (" Paris") for `"The capital of France is"` on the real FTW
  checkpoint, and the scalar reference agrees with it to 1.7e-6 of the logit
  scale (it used to be 605875260 off). Correctness is proven against the
  FreeToken GPU oracle plus the two-implementation cross-check, not against our
  own CPU path alone.
- **M2 API -- DONE**: sampling params, chat template + `/v1/chat/completions`, SSE.
- **M3 performance**: the NVFP4 expert Triton kernel (kernels + port + driver
  adapter + GPU gate DONE; decisions 24-26, 36), paged KV + radix, fast chunked
  GDN, CUDA-graph decode, prefill/decode split so decode stops re-feeding the
  prefix. Done: the engine decodes off the KV page table, the paged GQA decode
  kernel is live (decision 60), and CUDA-graph decode is owned by the engine
  (decision 61: per-batch-size graphs over a side stream, gated by
  `a_captured_engine_decodes_on_its_graphs`). The prefill MoE now runs the
  device-staged path (slice 1, decision 66) and, with the cache at
  `>= 2*num_experts` slots, streams whole layers with the copy/compute overlap
  (slice 2, decision 67). The former **serving blocker** (memory: an f32 KV default
  did not fit the device) is closed: KV now defaults to bf16 (decision 64), so a
  default config fits. The radix prefix cache moved to M5: it is meaningless
  without GDN snapshot donation (decision 65).
- **M4 offload**: LRU slot cache + fused copy + chunked staged prefill + whole
  layer prefill overlap (DONE, decisions 42-48, 66, 67); batch concurrency.
- **M5**: `/v1/responses` DONE (decision 109); hybrid_radix GDN snapshot donation (which is
  what makes the radix prefix cache real, decision 65) -- domain core, device
  primitive, generation-loop wiring, chunked prefill with mid-prefill snapshots,
  and the gated cross-request oracle DONE (decisions 68, 69, 70, 71); startup
  load tuning DONE (decision 72); throughput smoke DONE (decision 73);
  plus the section 8 experiments.
- **M6 agentic serving -- DONE.** Tool calling on `/v1/chat/completions`
  (decisions 74, 105); the decode-gap vendoring plan it hosted (decision 82) is
  closed per the R-plan sections in `TODO.md` section 8.

## 6b. M7 -- torch-less compute runtime (planned 2026-10-21)

Decision 114 and `plans/2026-10-21-torchless-runtime-candle-eval.md`. Replace
`tch`/libtorch with a Rust tensor runtime (candle 0.11 first, a minimal cudarc
layer as the fallback) while keeping every Triton cubin and the domain unchanged.
The old blockers in decision 17 no longer decide it: NVFP4/GDN are our kernels,
and graph capture is engine-owned; candle 0.11 has a primary-context cudarc
backend, raw pointers, cuBLAS BF16 GEMM and a public stream. Do the spike before
any port.

- [x] **M7.0 spike -- CLOSED as a no-go for candle (2026-10-23, decision 124).**
  Candle BF16 GEMM is argmax-equal but 14-20% slower on the per-layer prefill
  projections, and a captured graph containing `rms_norm` is not replay-exact
  because candle owns the intermediate buffers. The kernel-ABI and memory/load
  gates passed. The torch-less runtime takes the minimal-`cudarc` fallback.
- [x] **M7.1a GEMM/capture spike -- GO (2026-10-23, decision 125).**
  cudarc + CUDA 13.4 libcublas 13.8.0.4 is bit-exact and within 1.1% of tch on
  the prefill shapes; CUDA 12.9 cuBLAS is the 16-44% slowdown M7.0 blamed on
  candle. Engine-owned-buffer capture and cubin interop are exact.
- [x] **M7.1 runtime adapter (cudarc) -- landed (2026-10-23, decision 126).**
  `src/infrastructure/cudarc.rs` now owns a `Tensor` handle (bf16/f32/i32/i64,
  shape/strides/offset, shared buffer), from-slice/zeros/upload/download,
  view/reshape/narrow/transpose/contiguous, add/mul, bf16<->f32 cast, bf16
  `matmul_nt` on `gemm_bf16_nt`, `rms_norm`/`add_rms_norm` through the
  `add_rmsnorm` cubin, and row `index_select`. Generic elementwise kernels joined
  the `linear` manifest section. Per-op parity, capture replay and cubin interop
  are gated in `tests/cudarc_adapter.rs`. The devshell now ships
  `cudaPackages_13_4.libcublas` in a merged `CUDA_HOME` with
  `CUDARC_CUDA_VERSION=13040`; Triton keeps its 12.9 ptxas. Remaining for M7.3:
  the non-dense tch surface (exp/log/reductions/topk/softmax, f32 matmul/bmm,
  prefill conv1d, plain causal SDPA, cat/stack/expand/select and friends).
- [x] **M7.2 weights/load -- landed (2026-10-23, decision 129).**
  `models/qwen3_6/load_cudarc.rs` builds the typed text tower through cudarc with
  the same storage policy as the serving `tch` loader: bf16 widened, FP8 kept
  packed with its f32 row scale, the NVFP4 shared expert keeps its K-major banks
  plus the bf16 prefill weight, and the NVFP4 lm_head stays packed. The gated
  real-checkpoint load (`tests/cudarc_load.rs`) checks the three policies against
  the FTW bytes, reports 2.80 GiB logical / 3059 MiB VRAM, and asserts a
  cudarc-only process maps no libtorch. `domain::dequant` stays the host
  transform.
- [x] **M7.3 forward -- DONE (2026-10-23, decisions 130, 131, 132).**
  `models/qwen3_6/forward_cudarc.rs` carries the complete text tower and is the
  serving forward wired through `application/registry.rs`; the scalar oracle
  stays the CPU fallback and the gate. `tests/cudarc_engine_generate.rs` and
  `tests/engine_real_generate.rs` both reach the oracle token on the cudarc
  runtime.
- [x] **M7.4 kernels and capture -- DONE (2026-10-23, decisions 132, 134).**
  The launchers take the cudarc stream and raw storage. Decode capture is ported
  to cudarc (`infrastructure/decode_graph.rs`); the registry records one graph
  per batch size when `cuda_graph = true` + `kernel.triton` on CUDA, owns the
  padding state slot/page, and keeps the model alive with the graphs.
  `tests/decode_graph_capture.rs` proves bs=1 and bs=2 replay are bit-exact
  against `forward_decode_into`; `tests/device_decode_matches_refeed.rs` covers
  the eager step. Capture failure at load warns and serves eagerly.
- [x] **M7.5 remove libtorch -- DONE (2026-10-23, decision 132).**
  `tch`, `torch-sys`, `candle-*`, the C++ build script, `shim/`, the torch
  forward and the libtorch devshell closure are gone. The same gate set runs
  on `cudarc`; `cargo tree` contains no torch/tch/candle package.

## 6c. M8 -- a second checkpoint (scoped 2026-11-04, NOT STARTED)

The engine is model-agnostic by construction (a `models/` module, one registry
entry, and a kernel shape set), but only one checkpoint has ever been served.
This milestone is the path to a second one. It is **not started**: M8.1 names
the cheapest candidate (a shape-identical NVFP4 sibling that needs no kernel
work) and is the first open item; M8.2 only matters once a checkpoint's *shapes*
differ, and M8.3 waits for a real client need.

What actually varies, and what each seam costs:

| seam | where it lives today | cost when it changes |
| --- | --- | --- |
| tensor names / fused roles | `src/converter/model.rs` (one family, no arch dispatch) | a converter family |
| quant recipe | NVFP4 experts + FP8 dense, assumed | **a new grouped-MoE kernel** for FP8 or compressed-tensors experts |
| text tower | `src/models/<arch>/` + `registry::build` | a new arch module |
| kernel shapes | `SERVING_*` constexprs in `python/ferrum_kernel/signatures.py`, baked into the cubins; `kernel_abi`/launchers validate MoE hidden/inter/top_k and the attention/GDN geometry | a per-checkpoint cubin set (M8.2) |
| layer count, vocab, token ids | FTW meta + runtime args | nothing |

Candidates that fit this box (8 GiB VRAM, ~20 GiB of host expert banks; HF
sizes and configs checked 2026-11-04):

| checkpoint | size | arch | quant | cost |
| --- | --- | --- | --- | --- |
| `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` | 23.42 GB safetensors, same as the served checkpoint | `Qwen3_5MoeForConditionalGeneration`, **every dimension identical** to Qwen3.6-35B-A3B (text and vision: 40 layers, hidden 2048, 256 experts top-8, inter 512, 16/2 heads at 256, GDN 16/32 at 128, mrope `[11,11,10]`, vision depth 27 / hidden 1152, token ids) | modelopt `MIXED_PRECISION`, same groups (FP8 dense, `W4A16_NVFP4` group-16 experts + shared expert + lm_head) and the same `model.language_model.*` keys | **A: converter + gate only** |
| other Qwen3.5/3.6-35B-A3B NVFP4 fine-tunes | ~19-23 GB | same family | NVFP4 ok; compressed-tensors needs a reader | A or A + a reader |
| JEV-35B | ~19 GB | same family | all-FP8 experts | D: new FP8 grouped-MoE kernel |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | ~17 GB | `Qwen3MoeForCausalLM`: 48 layers, plain GQA (32 Q / 4 KV at 128), hidden 2048 but inter **768**, 128 experts top-8, no GDN, no shared expert, no vision, vocab 151936 | FP8 only (no NVFP4 release) | C+D: new arch module, new cubin set **and** FP8 experts |
| Gemma-4-26B-A4B | ~17 GB | different attention/norm/act | to check | C |
| Nemotron-3.5-Lightning-30B-A3B | ~19.6 GB | `NemotronH`: Mamba-2 hybrid | to check | C + new SSM kernels |
| Laguna-S-2.1, Inkling-Small, GLM-5.3-Flash, Qwen3.8-Flash-Next, A.X-K2, Kimi | 118-169 GB | - | - | out: they do not fit host RAM |

Ordered slices, each its own gated change:

- [x] **M8.1a Class A -- convert and gate `Ornith-1.5-35B-A3B-NVFP4` (eager
  path) -- DONE (2026-11-04).** The converter needed no change: 1148 dense + 240
  expert-bank tensors, 21,785,153,536 bytes in 3 shards (byte-identical layout
  to the reference), 167.6 s. Gates on the second checkpoint: `ftw_real_checkpoint`
  (layout invariants), `engine_real_load`, all five `engine_real_generate` tests
  (greedy answer " Paris"), `vision_smoke` (49 visual tokens, coherent
  description), and every `cuda_moe_matches_reference` gate (host plan, 256-token
  whole-layer prefill, decode-cache retention). The gates take the checkpoint
  from `FERRUM_FTW_DIR` (`tests/common`); the exact token-id pins stay on the
  reference checkpoint and a second checkpoint asserts semantics instead.
- [x] **M8.1b Class A -- a second checkpoint as a store path -- DONE (decision
  149).** `nix build .#ferrum-torrens-model-ornith` yields a servable FTW from
  the pinned HF snapshot, `model.variant` selects it, and the fetched artifact
  passed every gate. Store paths and gate results are in `DONE.md`.
- [x] **M8.1c Captured decode on a second checkpoint -- DONE (decision 148).**
  The divergence was never capture-specific: eager decode ran the dense gather
  plus `causal_sdpa` and `conv_prefill`, while a captured step runs paged
  attention and the fused GDN decode, and the two implementations disagree by
  up to 0.733 in a logit at the first shared-prefix step (12 bf16 ulps at that
  magnitude), so a near-tie flips (`pos=7`: eager gap 0.0049, `32` at 14.4408 vs
  `760` at 14.4358). One-token text decode now takes the device kernels on both
  arms and the gate reports `maxabs_delta = 0.000000` per step on both
  checkpoints.
- [x] **M8.1d Speed benchmark of the second checkpoint -- DONE.** `throughput_smoke`
  (517 prompt tokens, 128 decoded, eager and captured, two reps per checkpoint,
  alternating order): pp identical within noise (397.4 vs 392.3 tok/s eager),
  tg 3-5% lower on the second checkpoint (20.75 vs 19.80 eager, 20.60 vs 20.05
  captured) with an identical expert-step count, so the difference is routing,
  not a path change. Absolute numbers sit below the 32.8 tok/s baseline because
  the card was power/thermally capped during the session. Details in `DONE.md`
  147.
- [x] **M8.1e A dropped engine keeps its device slot banks -- CLOSED (decision
  163).** The residual was not an `Arc` clone and not the CUDA memory pool (the
  driver's own free count agreed with NVML, and a plain tensor drop plus a pool
  trim does return memory): the adapter's `Drop`-time `release_banks` is simply
  too late once the residency is being torn down. `Engine::retire` now asks the
  MoE port to release its cache *before* the residency drops, and a dropped
  engine returns its banks: 3945 of 7707 MiB free after `drop(engine)` before,
  7471 of 7514 after (a 526 MiB process baseline), stable after a 200 ms settle.
  Two unit tests pin the call (`release_residency` and `drop` each release
  exactly once), and `throughput_smoke` prints the driver's free count at every
  stage plus an optional `FERRUM_SMOKE_RELEASE_MOE=1` step. In-process arm loops
  no longer start poorer.
- [x] **M8.2 Class B -- per-checkpoint cubin set.** Serving shapes moved into
  `ServingShapes` (python/ferrum_kernel/signatures.py), threaded through
  `aot.py` via env/CLI flags, `nix/kernels.nix` parameterized by `profileArgs`,
  `build.rs` still embeds `FERRUM_KERNEL_DIR`, and the load-time guard now
  covers attention and GDN as well as MoE (`check_shapes`/`check_geometry`).
  Acceptance: an alternate set (hidden 2049, q_heads 17) builds and its manifest
  differs; the guard fires on mismatch. **One binary serves one checkpoint**
  (decision 146): no runtime manifest multiplexing.
- [ ] **M8.3 Class C/D -- a second architecture, only on real demand.** A
  plain-GQA MoE is the cheapest second arch because it *deletes* features (no
  GDN, no shared expert, no vision); it still needs FP8 grouped-MoE experts for
  the checkpoints that exist, so it is the most expensive path and waits for a
  client that needs it.

## 6d. M9 -- speculative decoding with the MTP head (planned 2026-11-04)

Port of FreeToken PR #844 (the MTP draft of their speculative-decoding stack:
#833 seams, #834 radix lookahead, #836 target verify, #841 shared GDN). Their
result on a single H100: accept length 3.36-3.74 of `k + 1 = 4`, and Qwen3.6-35B-A3B
decode **159 -> 261 tok/s (1.64x)**; the target verify makes every draft exact,
so the draft only moves the accept rate, never the output.

**Why this is cheap for us to try and what it is not.** Upstream refuses an FTW
checkpoint as a draft source because "the FTW conversion drops `mtp.*`". We have
no such escape: both our checkpoints *are* FTW, so keeping the head is step one.
But the head is small and already present: **19 `mtp.*` tensors** in
Qwen3.6-35B-A3B-NVFP4 (stacked bf16 experts `[256, 1024, 2048]` and
`[256, 2048, 512]`) and **785** in Ornith-1.5-35B-A3B-NVFP4 (the same weights
per-expert), all bf16, **~1.7 GB**. It is one *full-attention* decoder layer
(gated q `[8192, 2048]`, k/v `[512, 2048]`, q/k RMSNorm) plus MoE and a shared
expert, with `mtp.fc` `[2048, 4096]`, two pre-fc norms and `mtp.norm`; the
embedding and the LM head are the target's.

**What the engine is missing** (verified in the code, not from the PR):

| need | today |
| --- | --- |
| the head in FTW | the converter drops `mtp.*` (`converter/model.rs:253`, pinned by a test) |
| verify logits for every drafted row | the cached forward answers the last row only (`answers: vec![n-1]`; `forward_cudarc` rejects more) |
| commit `n` of `k+1` verified rows | the GDN state advances for the whole forward; there is no per-row commit |
| draft KV | no second pool keyed by the target's slot ids |
| the loop | no draft/verify/accept path in `generation.rs` |

Ordered slices, each its own gated change:

- [x] **M9.1 draft weights in the FTW.** Keep `mtp.*` (handle both the stacked and
      the per-expert layout), group it as a `draft` section in the index with meta
      (`has_mtp`, the maximum draft depth), and **quantize the draft's experts to
      NVFP4 in the converter** (round-to-nearest with the same group-16 layout the
      kernels already read), which takes 1.7 GB to ~0.5 GB. Gate: converter
      tests pass; `ftw_real_checkpoint` grows an `mtp` assertion. (DONE: converter
      keeps `mtp.*`, renames to `draft.*`, quantizes both layouts, emits
      `draft_*#L00000` banks; `has_mtp`/`max_draft_depth` in index meta.)
- [x] **M9.2 draft forward** (`models/qwen3_6/mtp.rs`): `embed(token_{p+1})` and
  the target hidden at `p` -> pre-fc norms -> `fc` -> one decoder layer ->
  `mtp.norm` -> the shared LM head, with the draft's own KV pool (one layer, 2 KV
  heads at 256: ~2 KiB/token, so 4096 tokens is 8 MiB per slot). It reuses the
  tower's attention/MoE ops; there is no new kernel. Gate: a host oracle of the
  draft layer against the device path, and the draft's next-token hit rate over
  a real prompt (the accept-rate proxy). (DONE for the host reference +
  converter: `mtp.rs` computes the draft forward on the host, the converter
  bakes the draft's GemmaPlusOne norms and emits its NVFP4 bank on both expert
  layouts. The *device* draft forward and its hit-rate gate are M9.5.)
- [x] **M9.3 verify.** Multi-row `answers` in the cudarc forward (project the
  drafted rows through the final norm + lm_head), then one forward over
  `[pending, d1..dk]` at the session's position. Gate: verifying `k+1` rows gives
  the same logits per row as `k+1` single-token forwards, token for token.
  (DONE: `run_tower_rows` projects every answered row and returns the final-norm
  hidden beside the logits; the M9.4 gate checks the per-row agreement.)
- [x] **M9.4 commit `n` of `k+1`.** No kernel change and no state snapshot: the
  verify runs the rows through the *decode* kernels (`DeviceRows::Sequential`)
  against a gathered copy of the slot state and stashes each linear layer's
  `conv_in`/`ba`; `commit_verify(rows)` replays just the accepted rows through
  the same `conv_decode` + fused `gdn.decode` launches against the live slot, and
  `KvCache::rollback` returns the rejected pages. Gate: after accepting
  `n < k+1`, the next step's logits equal a plain decode of the same `n` tokens
  (argmax exact; the value bound is the batched-GEMM drift, decision 151).
  (DONE: `tests/cudarc_spec_verify.rs` passes on both checkpoints.)
- [x] **M9.5 loop and config.** `[spec] algorithm = "mtp"`, `num_steps = 2`
  (off by default), draft -> verify -> accept -> stream accepted tokens, with
  stop tokens, `max_tokens`, abort and usage counted correctly. Batching stays
  out while speculating (`max_running_requests = 1`) for the first slice.
  (DONE: `application/spec_decode.rs` is the whole step over the domain ports,
  with five mock tests (seed, partial accept, full accept, carried draft, no
  room) and two engine-level tests proving a speculative run emits the plain
  run's tokens and honours a stop token; `generation` takes the step for a
  greedy, image-free, single-request decode and falls back otherwise; the
  registry loads the draft before the auto cache budget and clamps the batch to
  one. The device draft forward landed with it: `DraftWeights` from `draft.*`,
  a position-indexed bf16 draft KV on the model's runtime (2 KiB/token), a
  second `CachedExperts` over `FtwBanks::draft`, and a per-row LM-head argmax.)
- [x] **M9.6 gates and numbers.** Output **token-for-token identical** to greedy
  decoding with speculation on and off (the exactness contract), accept length,
  and a tg A/B (128 decoded tokens) with the reference checkpoint; prefill
  unchanged. Captured verify graphs are a later slice.
  (DONE at the measured lengths: `tests/engine_spec_generate.rs` passes on both
  checkpoints at 24 tokens. Accept length 1.50 drafts/step on the reference and
  2.57 on Ornith (k = 3). tg is **slower**: 12.2 vs 18.1 tok/s on the reference
  and 15.4 vs 16.7 on Ornith, because the draft's own forward costs more than
  the accepted tokens save -- see OPTIMIZATION.md R14. Two caveats recorded
  there: a 64-token reference run flips a near-tie at token 45 (residual batched
  GEMM drift), and the verified router must stay per-row (a batched router
  diverged Ornith at token 4).)
- [x] **M9.7 speculation that pays.** (CLOSED as a measured negative, with the
  arithmetic in OPTIMIZATION.md R14.) Landed: per-row verify routing (Ornith's
  accept 1.30 -> 2.57 and a systematic divergence gone), a `[spec] trust_margin`
  confidence gate for token-exactness, and per-phase instrumentation (`draft` /
  `verify` / `commit`) behind `FERRUM_SPEC_PROFILE=1`. The verdict: a verify row
  costs 39.4 ms at 4 rows against 48.7 ms for a plain token, so the *best
  possible* cost/token is 1.24/rows-per-token and rows-per-token is 1.66 at
  `k=3`; the measured result is 0.70x on the reference and 0.92x on Ornith (0.91x
  at `k=2`). Expert staging, not the implementation, sets the ceiling.
- [x] **R13 shared work: a resident expert working set -- CLOSED (2026-11-09,
  decision 162).** A route trace plus a validated policy simulator show no
  realizable policy beats strict LRU across workloads: a hindsight pin is worth
  -19% to -47% misses, a warmup-learned pin -11% to +6%, and LFU -19% on a
  repetitive prompt but +38% worse on varied prose. Capacity is the only robust
  lever (-39% / -2.3% for +256 slots) and is blocked by `BLOCK_C` being a
  power-of-two `tl.arange` bound plus the 8 GiB card. A miss costs 0.125 ms.
  `OPTIMIZATION.md` R15 S13.
- [ ] **M9.8 FreeToken spec gap -- superseded by Phase S-next (decision 210).**
  The historical MTP gap ran from 0.44-0.70x to a reported 0.955x at k=2 on
  the cold clean prompt. Subitems (a)-(e) below are complete or re-scoped;
  the current ordered questions are P0-P6 in `OPTIMIZATION.md`.
  (a) **device memory: LANDED (R14c)** -- the embedding is pinned host memory
  (+594 auto slots); the vision tower is no longer resident between requests
  (built on demand per image pass), so the 2048-slot ceiling holds for every
  deployment, and `text_only` is now a capability switch, not a load-time skip
  so auto reaches the 2048-slot kernel ceiling against FreeToken's 2012;
  plain 27.1 -> 32.9 tok/s. The router-gate half later landed (decision 193);
  the shared-pool experiment lost target capacity and is closed (decisions 208,
  210). Draft-residency rebalancing is a new P4 question, not the old shared
  2048-slot pool.
  (b) a captured verify (`rows = k + 1`) -- LANDED (M9.8b): `verify_cached`
  replays a captured graph when one is attached at load (one graph at
  `k + 1` rows, sequential GDN, hidden stashed for readback), falling back to
  the eager tower otherwise. Since decision 159 the graph is captured only when
  `[spec] mtp` is on, and a multi-row sequential replay no longer reshapes the
  whole state batch to one row (that bug made every capture fail and fall back
  to eager). The captured path itself still needs the decision-151 overlay gate:
  the store FTWs have no draft head. Slot validation in `commit_verify` now keys on
  the live cache slot so a captured (slot-agnostic) verify still commits;
  (c) a fused GDN commit -- LANDED (decision 198): the verify stashes each linear layer's
  post-conv k/v/ba and each row's conv window; `commit_verify` restores the accepted
  window and launches one `gdn_replay` per linear layer over the accepted prefix.
  The refresh draft computes its LM head only on the last row;
  (d) full-history draft KV -- LANDED (decision 186): prompt rows seed the draft
  pool and `chain_base = 0` uses them; an adopted prefix keeps the local-context
  fallback. This fixed the early accept-rate failure. Draft KV reuse across
  adopted prefixes remains open in Phase S-next P5;
  (e) `radix_lookahead` prefix keys
  `(t_i, t_{i+1})` -- LANDED (M9.8e): `HybridRadixIndex` now tags each donated
  snapshot with a lookahead token and refuses reuse unless the request's token at
  the boundary matches (wildcard for legacy commits); `kvcache_dev::commit`
  computes the lookahead from the committed boundary. Unit tests cover the key
  semantics. Decision 184 measured 0.59x at k=3; the later Phase S work reached
  a reported 0.955x at k=2 on the cold clean prompt. Decision 210 narrows the
  old verdict and Phase S-next holds the current work in `OPTIMIZATION.md`.

Non-goals: DFlash (the other method in #828), MTP for an architecture that ships
no head (Qwen3-Coder), TP > 1, and GGUF draft packs.

The original M9 risks are resolved or re-scoped: the draft bank costs 433 MiB
and leaves a 2048-slot target cache at the measured standing; k=2 beat k=3 on
that trajectory. The remaining questions are the Phase S-next exchange,
residency and long-context measurements. The host MTP draft still has no
device-oracle gate (TODO-cleanup A6), which belongs with P0/P2.

## 7. Decisions

The full log of confirmed decisions (numbers 1..210, stable -- code, tests and
`ARCHITECTURE.md` reference them by number) lives in `DONE.md`. This section
lists only the decisions that still bind open work; everything else there is
history.

- **210** -- **the spec audit supersedes broad closures with Phase S-next
  (2026-11-27, documentation and analysis only).** Source review at Ferrum
  `99c2e0f` and FreeToken `14119b8` confirms the reported k=2-over-k=3 A/B and
  small-M results, but finds: offline FreeToken rates used N instead of the
  server's N-1; Ferrum's harness hard-codes f32 KV against the probe's bf16;
  S7's k=3 phases sum to 3985 rather than 3945 ms; and the 1024-slot fp16
  control is harsher than the actual dtype delta. The old "capacity always
  beats speculation" and "nothing else can flip it" statements are retracted
  beyond their measured points. Phase S-next orders P0 harness repair, P1
  k/longer-output baselines and current-k2 attribution, P2 last-prompt-row
  relay, P3 speculation-off control, then gated memory, long-context and
  batched-spec experiments. `OPTIMIZATION.md` also carries overall PP/PG
  recommendations. No benchmarks or profilers were run for this decision.

- **209** -- **the fp16-draft/1024 lever is closed at its capacity control
  (2026-11-22).** Item 6 required an NVFP4-draft/1024 control before touching
  the converter, to separate precision from capacity. In a mirrored six-rep
  token-exact A/B on top of S6+k=2 (clean prompt, greedy, 128 tokens, captured,
  one process per rep under `prlimit`, `MemAvailable` checked) 1024 slots gave
  6.18 s / 20.71 tok/s and 4099-4183 ms verify over 44 steps, against 5.235 s
  / 24.45 tok/s and 3220-3228 ms at 2048; plain fell 25.52 -> 21.9 tok/s.
  All 12 reps were token-identical (md5 `ad678e0ad54a`) with accept `[42, 41]`.
  Two 2048 reps stalled to 5.81/5.87 s on host jitter, so medians are the
  headline. With k=2 the accept ceiling is 2/step: 83/44 is already 94.5% of
  it, so perfect precision can remove at most one step (~0.07 s), while the
  capacity loss costs ~0.95 s. An fp16 draft bank (~1.5 GiB instead of 433 MiB)
  would shrink the target cache further. No converter, bank or flag work was
  done. Full numbers in `DONE.md` decision 209 and `OPTIMIZATION.md`
  ("S10: fp16 draft / 1024 slots").

- **208** -- **the shared draft/target slot pool is closed; its gate half
  already shipped (2026-11-22).** Decision 193 already removed the widened
  router gate by reading the checkpoint's bf16 gate straight into f32 logits.
  The remaining half would put the draft's 256 resident experts into the
  target bank's slots, saving its separate 433 MiB allocation only by taking
  256 slots away from the target (2048 -> 1792). A mirrored six-rep A/B on top
  of S6+k=2, clean prompt, greedy, 128 tokens, captured, one process per rep
  under `prlimit`, measured 5.39 s / 23.75 tok/s at 1792 against 5.235 s /
  24.45 tok/s at 2048; verify rose 3218-3234 -> 3363-3380 ms over 44 steps.
  All 12 reps were token-identical (md5 `ad678e0ad54a`), accept unchanged at
  `[42, 41]`; the two 2048 reps that stalled to 5.88/7.09 s were host jitter
  (draft 755/472 ms, commit 494/2001 ms), so medians are the headline, and
  even the four clean 2048 reps all beat 1792. The shared bank also cannot
  hold an fp16 draft's ~1.1 GiB, so no live combination remains. No refactor
  or flag was kept. Full numbers in `DONE.md` decision 208 and
  `OPTIMIZATION.md` ("S9: shared slot pool").

- **207** -- **prefill hit-D2D has no opportunity in the single-request wall
  (2026-11-22).** The item-8 premise was ~20% resident routes at prefill entry;
  that number describes decode, not a fresh prefill. A host snapshot of
  `slot_for_id` at entry (`FERRUM_PF_HIT_TRACE=1`) showed 10240/10240 misses in
  both gate engines: `reset_staging` after graph capture and one request per
  engine leave the LRU cold, so the existing whole-layer DMA stream already
  moves the minimum bytes. The prototype (resident experts read from their LRU
  slots, misses staged into the double buffer by `cuMemcpyBatchAsync`) was
  token-exact, but index_copy cost 1778 ms of prefill against 1281 ms for the
  whole-layer stream, and batched DMA cost 1284 ms with a 5.29 s single-rep
  128-token wall against the S6+k=2 baseline of 5.235 s. No six-rep A/B was
  run: there is no hit to exploit, so no ordering of a flat arm can win.
  Reverted, no flag or code kept; `moe_prefill_hit_d2d` stays out of MVP scope
  (section 2). Full numbers in `DONE.md` decision 207 and `OPTIMIZATION.md`
  ("S8: prefill hit-D2D").

- **206** -- **k=2 is the spec default; 3 verify rows beat 4 on the full wall
  (2026-11-22).** The verify's expert union is driven by `k+1` rows, so
  cutting `num_steps` 3 -> 2 removes a row from every layer's copy for every
  step. Two mirrored six-rep A/Bs on top of S6 (clean prompt, greedy, 128
  tokens, 2048 slots, one process under `prlimit`) moved spec 23.85 -> 24.45
  tok/s median (5.37 -> 5.235 s, 12/12 paired wins, paired savings median
  0.15 s); all 24 reps were token-identical. Accept fell 2.53 -> 1.89 per
  step (36 -> 44 steps), but verify fell 93.3 -> 73.3 ms/step and draft
  10.4 -> 5.45 ms/step, more than paying for the extra steps. Plain stayed
  25.5-25.7 tok/s, so spec is 0.955x, still short of break-even; decision
  201's park stands. `default_spec_num_steps` and the harness fallback are
  now 2. Full numbers in `DONE.md` decision 206 and `OPTIMIZATION.md`
  ("S7: k=2 / three verify rows").

- **205** -- **S6: a seed-only draft prefill lands a small, token-exact wall
  win (2026-11-22).** The prompt's draft pass used to run the full decoder
  layer and return a hidden the first speculative step discards.
  `draft_seed_kv` now stops after the qkv projection and stores K/V directly;
  `FERRUM_SPEC_SEED_ONLY=0` keeps the old path for A/B. The draft prefill timer
  drops 440 -> 2 ms, but the sync moves into the first steps: paired profiles
  show draft 148 -> 373 ms and commit 143 -> 255 ms over 36 steps, verify
  3393 -> 3317 ms. In a 12-rep order-balanced A/B (clean prompt, k=3, 128
  tokens, 2048 slots, captured, greedy, one process under `prlimit`) the spec
  wall went 5.52 -> 5.40 s median (23.2 -> 23.65 tok/s, +2.2%, 6/6, paired
  savings 0.06-0.14 s), token ids identical in every rep. The projected +8.7%
  from the timer alone does not hold: about half is deferred into the first
  steps. Spec still loses to plain 25.6; decision 201's park stands. Full
  numbers in `DONE.md` decision 205 and `OPTIMIZATION.md` ("S6: seed-only
  draft prefill").

- **204** -- **pinned async staging cuts vision encode 2.53x (2026-11-22).**
  The process-level host-weight cache copies the widened f32 weights once into
  one page-locked buffer (paid once per process, not per image tower rebuild);
  `stage` now issues a single `cuMemcpyBatchAsync` from a fixed source range
  into the two-slot device ring on the device stream, so the blocking pageable
  H2D and the full `synchronize()` per weight are gone.
  `FERRUM_VISION_ASYNC_STAGE=0` restores the old path for A/B; a failed page
  lock falls back to it. Two order-balanced six-rep A/Bs (mirrored order,
  5 encodes/process under `prlimit`) moved steady-state encode from 490.6 to
  194.1 ms median (2.53x, -60%); the host-oracle gate remains token-identical
  (mean rel 1e-5, max 2.8e-4). Full numbers in `DONE.md` decision 204.

- **203** -- **the 32-row attention tile also serves the K=16 batch
  (2026-11-22).** `PagedAttention::decode` now selects
  `paged_attention_splitk_stage1{,_bf16}_small_m` for `2 <= rows <= 16`
  (was `2..=8`) behind the existing `FERRUM_ATTN_SMALL_M=0` flag; no new
  cubin. Device numerics are bit-exact at 16 rows (0/65536 differences).
  Two order-balanced six-rep batched A/Bs (mirrored orders, all 12 token
  checksums equal) moved aggregate decode 118.1 -> 120.0 tok/s median
  (+1.6%, first run +2.2%, confirmation +1.1%); paired CUPTI shows stage1
  47.90 -> 33.88 us/call at a fixed 3950 calls. Small but consistent; full
  numbers in `DONE.md` decision 203.

- **202** -- **the 16-row fp8 tile now serves the K=16 batch (2026-11-22).**
  `Fp8Linear::gemm` selects `fp8_gemm_small_m` for `2 <= M <= 16` (was
  `2..=8`), so decision 182's K=16 serving default no longer pays the
  128-row tile; m=1 keeps split-K gemv and prefill keeps the 128 tile.
  Device bit-exactness was re-gated at m=4 and m=16 across all four real
  weight shapes (391,680 outputs, 0 differences). The six-rep order-balanced
  batched A/B (K=16, 24 tokens/request, graph on, token checksum equal in
  all reps) moved aggregate decode 95.9 -> 118.5 tok/s median (+23.6%).
  This is the durable Phase 3 serving win, independent of the spec verdict.
  Full numbers in `DONE.md` decision 202; the attention stage1 tile's cap
  was extended to 16 in decision 203.

- **201** -- **the reconciled wall parks spec; S4's beam gate fails
  (2026-11-22, instrument pass + negative probe, no engine change).** The
  spec prefill is 1282 ms target + 439-449 ms sequential draft, the verify
  really is ~94 ms/step (CUPTI and phase timers agree on the exact 36-step
  cut), and host glue is only ~4 ms/step. Perfect 3/3 accept without S6
  gives ~25.1 vs plain 25.5 tok/s; S6 plus ~+0.1 accept is ~+1%, so S6 was
  parked then (it later landed as decision 205, still short of plain). The
  `FERRUM_SPEC_TOPN=1` probe found prefix-conditional top-2
  coverage 28/32 = 0.875 at the weak third position with no top-3 gain,
  below the pre-registered "near 1.0" beam gate; the beam stays closed.
  The S2 wall headline and the review's other accounting corrections are in
  `DONE.md` 198-200 and `OPTIMIZATION.md` ("Reconciled full wall").

- **200** -- **the 32-row verify attention tile is a gap-shrinker, not a sign
  flip (2026-11-22).** `paged_attention_splitk_stage1{,_bf16}_small_m` with
  `BLOCK_N = 32` serves `2 <= rows <= 16` (extended in decision 203);
  verify 96.24 -> 94.44 ms/step and
  spec 22.9 -> 23.13 tok/s in a token-exact n=6 A/B at flat plain, with the
  exact 36-step CUPTI cut showing stage1 2.917 -> 1.248 ms/step at a fixed
  10 calls/step and every other top kernel flat. The tile is not bit-exact
  (2/16384 bf16 outputs differ by one ULP): the gate standard is now
  explicitly "ULP-level tiles accepted on token equality plus a margin
  audit", with a documented one-ULP-on-<=2-outputs tolerance at m=4.
  Full numbers in `DONE.md` decision 200.

- **199** -- **the 16-row fp8 cubin lands the verify budget, not the exchange
  (2026-11-22).** `fp8_gemm_small_m` is a second cubin from the same Triton
  source (`BLOCK_M = 16`, unchanged N/K tiles and K order), dispatched by
  `Fp8Linear::gemm` for `2 <= M <= 8` behind `FERRUM_FP8_SMALL_M=0` for A/B
  (extended to `2 <= M <= 16` for the K=16 serving default in decision 202).
  Bit-exact on device and in the selftest. The token-exact interleaved n=6 A/B
  at 2048 slots cut verify 113.75 -> 95.03 ms/step and spec 20.5 -> 23.1
  tok/s at a flat 25.5 plain (ratio 0.804x -> 0.906x), inside the probe's
  projected -19-20 ms/step; the exact 36-step paired CUPTI cut puts fp8 gemm
  28.566 -> 10.205 ms/step at a fixed 80 calls/step. The pre-registered
  100.3 ms verify budget is met, but the full spec step still loses, so judge
  the stop condition on the full-wall token rate (decision 201).
  Numbers and gates in `OPTIMIZATION.md` ("S3: the 16-row fp8 tile").

- **198** -- **S2: fused GDN replay + last-row-only refresh head lands the
  commit target (2026-11-22).** Commit 10.50 -> 3.00 ms/step, spec 18.4 ->
  20.6 tok/s at flat plain; a second stream was rejected because after the
  fusion only ~0.2-0.3 ms/step of device replay is independent of a refresh
  that synchronizes. Verify still exceeds break-even, so S3 stays the only
  sign-flip-sized lever. Full history in `DONE.md` decision 198.

- **197** -- **the spec sign-flip lives in the verify's dense stage; Phase S
   is re-scoped (2026-11-22, probe + plan change, no engine code).** S1
   makes the exchange inequality a measured fact: break-even is plain_step
   x tokens/step ~= 100.3 ms/step and the verify alone is 113.8, so no
   draft/commit/accept work can flip the sign (0.88x ceiling at the current
   accept, 0.97x at FT-parity accept). The old S3 (prefetch overlap) is
   closed by Decision 196 and replaced by the small-M tile retile: the
   verify's fp8 projections batch m=4 rows per call but run on the
   `GEMM_BLOCK_M = 128` cubin tile (360 us/call vs the m=1 path's ~54 on the
   same ~1.11 GiB/step of weight reads); the probe
   (`scripts/fp8-gemm-small-m.py`, a JIT lowering in the FreeToken reference
   venv, quoted as a ratio onto the CUPTI baseline) projects fp8 28.8 ->
   ~8.4-9.6 ms/step, bit-exact at unchanged BLOCK_K. S2's target is restated
   (commit 7.69 -> ~4-5: fuse the replay, de-serialize the refresh draft;
   the refresh pass is real work and stays). The stop condition is judged
   against the pre-registered inequality, and the retile also de-pads the
   K=2..16 batched decode path (to be measured separately). Full numbers and
   gates: `OPTIMIZATION.md` ("S1: the verify step", "Verify dense-stage
   probe", Phase S).

- **196** -- **verify-expert prefetch overlap is infeasible (2026-11-22,
  negative result, no code).** S1 measured the captured verify at 2048 slots
  as GPU copy-bound: 60.5 ms of its 107.3 ms union busy is
  `_index_copy_multi_kernel`, from the 4-row expert union. The proposed lever
  (prefetch the union during the ~4 ms draft phase) has three blockers: the
  router ids are computed on-device inside the verify and depend on hidden
  states that do not exist until the verify runs (DONE.md 89); a 60 ms pinned
  H2D at the ~13 GB/s floor cannot hide in a 4 ms window (DONE.md 75); and the
  same-layer second-stream split was tried and was neutral (DONE.md 97,
  reverted -- `index_copy` CTAs hold all SMs while PCIe-stalled). The 4-row
  union is structural bandwidth on this 8 GiB card. S4's accept-coverage probe
  is the remaining measured lever (FT 0.960 vs our 0.843). Full analysis in
  `OPTIMIZATION.md` ("Decision 196 feasibility").

- **195** -- **2048 slots is the speculative standing (2026-11-22).** Sweep
  {512, 1024, 2048} was token-exact but verify fell 175 -> 133 -> 116 ms/step
  while plain sped up too, so the ratio never improved monotonically. Six
  interleaved reps at 2048: plain 25.7 / spec 20.05 tok/s full-wall (0.78x),
  verify 113.9 ms/step, accept 2.53/step. FT spec cannot load at 2048 (the
  extra 1 GiB draft bank OOMs beside a 2048-slot expert cache); its 1024 pair
  is 1.202x at accept 0.960 and is the recorded reference bracket. Every
  later Phase S measurement uses 2048. Full numbers in `DONE.md` 195.

- **194** -- **the verify MoE hand-off accumulates like decode (-48
  nodes/verify step).** `FERRUM_MOE_RESULT_ADD_VERIFY` extends decision 192's
  `out = out + routed` from `t=1` to the 4-row verify; prefill keeps the
  overwrite path. Token-identical arms and -48 kernels/step on CUPTI, but span
  and tg are flat -- kept on the node-count axis, never claimed as a speed win.
  Full numbers in `DONE.md` 194.

- **193** -- **the MoE router GEMM takes bf16 operands and produces f32 logits
  (-40 nodes/step).** `moe_router_logits` calls the new `matmul_nt_bf16_f32`
  (cuBLAS `gemm_ex`, bf16 A/B, f32 C, f32 compute) instead of casting the
  activation and gate to f32 first; the gate is loaded in the dtype the flag
  selects so the old arm stays honest. Default on via
  `FERRUM_MOE_ROUTER_BF16`, `=0` old path. Device logits bit-exact, 6-round
  interleaved A/B identical ids, 1009.5 -> 969.5 kernels/step and -0.20 ms
  device busy, but span/tg flat inside noise (one host stall in the new arm).
  Kept on the node delta, not claimed as a speed win. Full numbers in
  `DONE.md` 193.

- **192** -- **the decode MoE hand-off writes `out = out + routed` straight into
  the `se`-seeded buffer, skipping the result copy (-40 nodes/step).** The
  `accumulate` field on `MoEDeviceRequest` selects it; default on via
  `FERRUM_MOE_RESULT_ADD`, `=0` old path. Decode only: a prefill passes a narrow
  output view and keeps the overwrite copy. The device add-vs-copy-then-add test
  is exact and a 6-round interleaved A/B decoded identical ids with 1049.5 ->
  1009.5 kernels/step, but span/tg are flat within noise (one host stall in the
  fused arm). Kept on the node delta, not claimed as a speed win. Full numbers
  in `DONE.md` 192.

- **191** -- **the MoE staging copies and the q/gate de-interleave fuse into
  their following ops (-60 nodes/step).** Two new cubins, `moe_stage_copy` and
  `deinterleave_qnorm`, default on via `FERRUM_MOE_STAGE_COPY` /
  `FERRUM_DEINTERLEAVE_QNORM`, `=0` old paths. Both device bit-exactness tests
  pass; a 6-round interleaved A/B decoded identical ids with 1109.5 -> 1049.5
  kernels/step and -0.10 ms device busy, but no resolved wall win (span and tg
  inside noise). Kept on the node delta, not claimed as a speed win. Full
  numbers in `DONE.md` 191.

- **190** -- **the conv state is addressed by device slot in the GDN conv kernel
  (-60 nodes/step, no resolvable wall win at 3 rounds), still bit-exact.**
  `conv_decode_pool` indexes `state[slot]` in place, folding the per-layer conv
  gather/scatter into the conv; completes the GDN state-path fusion of 189.
  Default on via `FERRUM_CONV_POOL_STATE`, `=0` old path. Device bit-exact test
  passes; a 3-round interleaved A/B decoded identical ids with 1169.5 ->
  1109.5 kernels/step but span -0.014 ms and tg -0.07 tok/s (inside noise).
  Kept on the node delta, a real -0.14 ms device-busy reduction and zero
  correctness risk -- explicitly *not* claimed as a measured speed win. Full
  numbers in `DONE.md` 190.

- **189** -- **the recurrent state is addressed by device slot in the GDN decode
  kernel (-60 nodes/step), still bit-exact.** `gdn_decode_pool` reads/writes
  `state[slot]` in place, folding the per-layer rec-state gather/scatter into the
  recurrence (FreeToken's fused replay shape). Default on via
  `FERRUM_GDN_POOL_STATE`, `=0` is the old path. A device test proves output and
  written-back state are exact; a 3-round interleaved A/B decoded identical ids
  with 1229.5 -> 1169.5 kernels/step and a 29.37 -> 28.82 ms span win (3/3). The
  conv-state gather/scatter stays; fusing it is the analogous next cut. Full
  numbers in `DONE.md` 189.

- **188** -- **the GDN router is one bf16 GEMM (-60 nodes/step), still bit-exact.**
  Replaced cast -> f32 GEMM -> cast with a single bf16 GEMM in the 30 GDN layers.
  A device test proves the two paths are bit-identical on router geometry, and a
  3-round interleaved A/B decoded identical ids with 1289.5 -> 1229.5 kernels/step
  and a small span win (3/3 rounds). Kept on the exact node delta. Future
  forward-local rewrites must be measured through the full forward: the first
  probe caught a stale prefill `ba` reference the CPU gates could not. Full
  numbers in `DONE.md` 188.

- **187** -- **host readback is not the spec bottleneck; do not re-chase it.**
  Batching the per-row `to_host_f32` calls cut ~20 device syncs per step and a
  few hundred in prefill, with a small, token-exact speedup. A host profile puts
  a spec step at ~127 ms: ~64 ms GPU sync, ~44 ms `cuGraphLaunch` CPU, ~7 ms all
  other host work. The ~1.5 s outside the step timers is prefill, not per-step
  overhead. The next lever is prefill draft cost, verify GPU time or graph node
  count, never another readback micro-optimization. See `DONE.md` 187.

- **186** -- **full-history draft KV fixes the accept rate, not the exchange
  rate.** Seeding the MTP KV from the prompt raised accept from 0.37 to 0.92 at
  k=3 and the spec/plain ratio from 0.59x to 0.87x (one controlled rep, token
  exact). Spec decode is still slower because the verify step dominates; next
  lever is verify cost, not draft context. Full numbers in `DONE.md` 186.

- **184** -- **speculative decode is token-exact under capture but is a measured
  performance negative: k=3 is 0.59x of plain at 2048 slots (40 W), against FT's
  1.06x.** The captured verify uses a fixed scratch arena; plain decode keeps the
  capture pool. `commit_verify` replays accepted rows from stashed GDN inputs.
  Revisit only with a cheaper verify or a higher accept rate (1.10/3 here vs
  FT's 0.72); the current engine has no queued spec work.

- **143** -- **video input is deferred, and it is a milestone, not wiring.** The
  checkpoint is a VL model (`video_token_id` 248057, `temporal_patch_size` 2,
  per-frame timestamp tokens), but serving video needs: real t=2 temporal patch
  assembly (today both vision paths duplicate a still frame into both temporal
  slots), a `(gt, gh, gw)` grid per frame, timestamp rendering in the chat
  template, per-frame mrope runs (each advancing the counter by `max(gh, gw)`),
  an extended host oracle (FreeToken is text-only and the runtime has no
  transformers/torch), and the serving cost of hundreds-to-thousands of extra
  tokens per clip. No client here needs it and no OpenAI video input surface
  exists to target. If a real client does, the first slice is **client-supplied
  frames** (a `frames: [data-url]` field, per-frame grid) with no demuxer
  dependency; ffmpeg bindings only once upload is actually required. Video stays
  out of scope (section 2) until then.

- **144** -- **a rebuild that finds the GPU full is a retryable `503`, never a
  crash or a `4xx`.** An idle-released engine needs VRAM again on the next
  request, and another process may hold it. The condition is classified at the
  allocation that failed (`MoEError::OutOfMemory` -> `RegistryError` ->
  `RebuildError` -> `EngineError` -> `JobError`) and answered `503` with code
  `out_of_device_memory` and `Retry-After: 5`, keeping the engine cold so the
  next request retries. Two rules bind open work: never flatten this error to a
  string between the worker and the handler (it would become a `422`), and keep
  the text seam in `domain::expert_kernel::is_out_of_device_memory` as the only
  textual match, because the driver reports OOM as a string only. Streaming
  handlers must call `AppState::ensure_resident` before their SSE headers, or
  the refusal arrives behind a `200`.

- **146** -- **one binary serves one checkpoint, with the cubin set built for
  that checkpoint's shapes.** A second checkpoint is never a runtime manifest
  choice: `nix/kernels.nix` builds one set for a shape profile, `build.rs`
  embeds it, and the process refuses a checkpoint whose attention, GDN or MoE
  geometry disagrees with the embedded manifest (M8.2 extends the MoE-only
  `check_shapes` to the rest). The reason is ambiguity, not size: the whole
  set is ~7 MB, but two resident checkpoints already contend for the ~20 GiB of
  host expert banks, and the deployment is one service with one `model.path`.
  The first second checkpoint (`Ornith-1.5-35B-A3B-NVFP4`) needs no new set --
  every dimension and the quant recipe match the served checkpoint -- so M8.1
  is converter + gate work, and the AOT slice (M8.2) waits for a checkpoint
  whose shapes actually differ.

- **148** -- **one decode implementation: a one-token text step takes the device
  kernels whether or not a graph replays it.** Eager decode used the dense
  gather plus `causal_sdpa` and `conv_prefill`; a captured step uses the paged
  attention kernel and the fused GDN decode. Those are two implementations of
  the same math that do not agree numerically -- 0.733 in a logit at the first
  shared-prefix step on the second checkpoint, roughly 12 bf16 ulps, which is
  structural and not one-ulp noise -- so an emitted token flips on any near-tie
  and "the replayed graph changes nothing" stops being a testable claim.
  `forward_cached` now routes `n == 1` with flat positions through
  `decode_one_cached`, which stages exactly the tensors a captured row stages
  (one i32 each for the id, position, location and state slot, plus the row's
  filled location window), so both arms run the identical launch sequence. Two
  deliberate exceptions: a prefill chunk (`n > 1`) keeps the dense causal path,
  whose whole point is that shape, and an image request's decode keeps it too,
  because its mrope positions are not the flat ones the paged kernel takes; a
  captured graph skips image requests for the same reason. The rule binds open
  work: never add a second decode implementation, because a bit-identical gate
  is the only honest test of capture fidelity.

- **149** -- **a served checkpoint is selected by `model.variant`, and the
  store conversion is the gated artifact.** `nix/checkpoints.nix` holds the
  repo, the fixed-output NAR hash of the HF snapshot and the advertised name;
  the flake builds one package per entry and the module defaults `model.repo`,
  `model.hash` and `servedModelName` from the variant, so a second checkpoint
  is a table row, not a second binary (decision 146 still binds: one binary,
  one checkpoint). Refresh a hash with `scripts/fetch-hf-hash.sh`; it verifies
  every LFS sha256 and prints the `nix hash path` value. Gate the **store**
  artifact, not a hand-converted copy: the fetched HF snapshot can differ from
  a local export (Ornith's shard 2 did), and the converter can pack tensors in
  a different order (the reference Rust FTW did), so `FERRUM_FTW_DIR` takes the
  `nix build` output. The local `.model-cache` is disposable.

- **150** -- **speculative decoding drafts with the checkpoint's own `mtp`
  layer, and the draft may be approximate.** The target verify makes every
  emitted token exact (the output must equal plain greedy decoding token for
  token), so only the accept rate depends on draft precision; that is what makes
  a 1.7 GB bf16 MTP head viable on an 8 GB card once the converter quantizes its
  experts to NVFP4. The head is kept in the FTW (the upstream FreeToken port
  cannot do this from an FTW because its conversion drops `mtp.*`; both of this
  repo's checkpoints are FTW). No separate draft model and no DFlash in M9;
  batching stays at one request while speculating until the per-row GDN commit
  is understood.

- **113** -- the kernel artifacts are **built by Nix, never committed**
  (`nix/kernels.nix`). `build.rs` requires `$FERRUM_KERNEL_DIR` and copies its
  `kernel/` tree into `OUT_DIR`, so a cargo build runs in the devshell. Do not
  add a checked-in fallback: the sources under `python/ferrum_kernel/` are the
  only artifact source, and `nix build .#kernels` is the build gate.
  `scripts/check-kernels.sh` is the fast sm_120 lowering check (no cross-root
  artifact comparison, which cannot work because ptxas embeds the source path).
  Binds the devshell env (`FERRUM_KERNEL_DIR`, `FERRUM_PYTHON`) and the verify
  line in `AGENTS.md`.
- **114** -- **candle 0.11 is a viable torch-less tensor-runtime candidate**;
  the old rejection (decision 17) turned on NVFP4, GDN and a graph-capture API,
  and the first two are ours while capture is now engine-owned (see
  `plans/2026-10-21-torchless-runtime-candle-eval.md`). This is a spike
  commitment, not a port commitment: M7.0 must prove BF16 cuBLAS GEMM parity
  and speed on the real prefill shapes, capture/replay of candle ops on our
  stream, and raw-pointer interop with one cubin. If it fails, the fallback is a
  minimal cudarc tensor layer. The domain, scalar oracle, FTW reader and every
  Triton cubin stay put; only the device-resolution module (then
  `infrastructure/torch.rs`, now `device.rs`) and the model forward move.
- **132** -- **the torchless cudarc runtime is the serving path and libtorch is
  removed.** The deliberate implementation detail and gate numbers live in
  `DONE.md` decision 132. Nothing may reintroduce `tch`, `torch-sys` or `candle`.
- **134** -- **decode CUDA-graph capture is ported to cudarc** (decision 134,
  `DONE.md`). `cuda_graph = true` captures per batch size only when
  `kernel.triton` is on and the device is CUDA; otherwise it warns and serves
  eagerly. `BuiltModel` declares `captured` before `model` so the graphs (which
  bake weight/pool addresses) drop first. A capture that fails at load warns and
  falls back to eager rather than failing the build.
- **138 (follow-up)** -- **prefill double-buffer is fixed at `2 * num_experts`
  slots** (`select_buffer_slots`). Size it from the routed expert ids of the
  prefilled tokens (floor `num_experts`) so short/vision prompts free only what
  they need. Parked: needs router-before-staging and a variable copy-row rebuild;
  cost today is coldest-slot churn that LRU pressure already reclaims. See
  `OPTIMIZATION.md` "Candidate: dynamic prefill buffer".
- **139 (completed)** -- vision tower moved onto the cudarc runtime (f32
  device forward, `vision_cudarc.rs`), see `DONE.md` 140.

- **94** -- the whole-layer prefill's buffer is the `2 * num_experts` **coldest**
  slots chosen by `usage.argsort` (`select_buffer_slots`); it frees exactly those
  and rebuilds the copy rows + `victims` slot map each prefill. No code may call
  `reset_staging()` around a prefill or between requests, and the decode LRU must
  survive a prefill (gate: `a_prefill_retains_the_decode_expert_cache`).
  KV/state pools are per-request and are freed at `commit`/`end`, never with the
  expert cache.
- **93** -- the shared expert stays NVFP4 in VRAM: `Dense::apply` runs the dense
  NVFP4 GEMV for `m <= 8` and bf16 above. The dense GEMV takes `K_WORDS` at
  runtime so one cubin serves the head and the shared `down`; do not make it a
  constexpr again.
- **92** -- all serving forwards run on one `application::dispatcher::Dispatcher`
  worker (decision 92), which batches whatever is queued up to
  `model.max_running_requests`. New server work must submit a `Job` rather than
  call `generation::generate` from a handler: the one CUDA stream, MoE slot cache
  and prefix tree are single-instance. A request carries its own `seed` for
  reproducibility. This binds the HTTP layer and `Engine`'s batched path.
- **90** -- `[moe] cache_size_slots` is an integer or `"auto"`, **default auto**
  (decision 90). `registry::resolve_cache_slots` sizes the expert cache from the
  free device memory after the tower and KV pool are resident, minus a 512 MiB
  reserve (1 GiB before decision 127), clamped to `[256, BLOCK_C 2048]`. The
  config field is
  `config::CacheSize`; `BuiltModel::cache_size_slots` carries the resolved value.
  This binds the config surface (TODO section 4) and the R6 blockers recorded in
  `OPTIMIZATION.md`: the `moe_lru` top-k is gated on the interpreter not running
  `tl.topk`; the GDN/attn projection gap is the absent W8A8 `torch._scaled_mm`;
  the shared expert stays bf16 until our dense NVFP4 kernel has an M>1 path.
- **88** -- decode is profiled per stage on both engines, and the top Rust lever
  is the two NVFP4 GEMV kernels, not staging or activation dtype. Instruments:
  `scripts/freetoken_probe/` (non-invasive CUDA-event/torch-profiler probe of the
  read-only reference) and `FT_PROFILE=1` (`infrastructure/profile.rs`, driver
  timing events on the uncaptured `run_tower`). **Verified 2026-10-17 in
  `OPTIMIZATION.md`** (which corrects two of its own claims): the reference's MoE
  GEMV is ~3.5-3.8 ms/token (the 8.8-at-1900 figure was one outlier step), our
  `moe_copy` is miss-proportional and PCIe-bound (NOT a fixed-cost launch -- the
  flatness was our 74-84% miss rate at 512-2048 slots), and the ratio causes are
  source-confirmed (byte loads + per-iter `tl.sum` + LUT, vs int32 wide loads +
  deferred reduction + bit-trick dequant). It bound item 22 and the R1-R6
  remediation plan in `OPTIMIZATION.md`. **R1/R2 are now applied (decision 89)**
  -- the two GEMVs are marlin-style and the head is K-major, taking captured tg
  10.6 -> 16.7 at 512 slots; R3 is withdrawn (the next layer's ids are unknowable
  during this layer's compute), so the remaining levers are R4/R5/R6. This
  supersedes decision 82's "keep our own NVFP4-MoE kernel" for decode.
- **87** -- the mixer activation stream is **bf16**, matching FreeToken's model
  dtype (decision 82's "one real divergence"). `rms_norm`, `linear`/`Dense::apply`,
  `conv_decode`, the GDN `gdn_decode` q/k/v/ba/out, the paged attention q/out and
  the MoE/shared-expert outputs are bf16; the recurrent/conv state, the router
  softmax/top-k, the per-row scales and the logits stay f32. The vendored cubins
  take bf16 pointers (store casts in-kernel). Throughput neutral (activation bytes
  are negligible vs the weight read, decision 81); kept for reference parity. A
  bf16 router matmul was tried and reverted: it shifted the decode argmax past the
  device gate, so the router stays f32.
- **86** -- the GDN decode conv is the vendored fused `conv_decode` kernel
  (fused depthwise causal conv + silu, in-place `[rows, conv_dim, K-1]` f32
  state), replacing `conv1d_silu_step_batch` on the device path (OPTIMIZATION.md slice
  3, the conv half). It reads the checkpoint's `[conv_dim, 1, K]` filter as
  `[conv_dim, K]`, takes `x`'s row stride so the qkvz narrow goes straight in,
  and outputs a contiguous `[rows, conv_dim]` buffer the recurrence reads. The
  `conv_decode` cubin is a `linear`-section contract. Throughput neutral (the
  conv is not the cost); it binds the remaining slice-3 work (bf16 mixer
  activations), which would need a bf16 variant.
- **85** -- the staging `lru_ensure` cache ceiling is 2048 slots
  (`SERVING_BLOCK_C`, `SLOT_BITS` 11). It is the largest power of two that still
  fits the 8 GiB target at the current non-slot footprint, and it unblocks growing
  `moe.cache_size_slots` past the old 512 (item 21, E4). The config default stays
  512; a larger cache is opt-in. MoE is ~17% of decode, so the win plateaus at
  ~1536 slots (tg 10.6 -> 11.5).
- **84** -- the FP8 projections are the vendored W8A16 kernels
  (`fp8_gemv`/`fp8_splitk_reduce`/`fp8_gemm`, decision 82 slice 2), reading the
  resident e4m3 weight + per-row scale directly; `Dense` holds either a bf16
  weight or the packed FP8 bytes, and the launcher lives in the `Dense` so the
  dispatch needs no new call-site argument. The W8A8 `torch._scaled_mm` path is
  dropped (`tch` does not expose it; W8A16 at M=1 is within ~0.5%). tg 10.3 ->
  10.9, VRAM -1.22 GiB. Growing the cache past 512 slots is blocked by the
  staging kernel's baked `BLOCK_C`.
- **82** -- the decode gap is closed by **vendoring FreeToken's own Triton
  kernels** into `python/ferrum_kernel/` (FLA MIT, FreeToken Apache-2.0;
  attributed) and AOT-compiling them through our pipeline, with **libtorch kept
  as the generic/CPU fallback** and our own paged-attention + NVFP4-MoE kernels
  kept. The formats already match (same FTW weights, GDN state `[slots, NV, K, V]`
  f32, conv state `[slots, dim, K-1]`, per-row FP8 scales); the one real
  divergence is that our mixer runs **f32 activations where FreeToken runs bf16**.
  `flashinfer` (C++/CUDA extension) and `torch._scaled_mm` (libtorch op) are not
  vendorable; the Triton `fp8_pertensor_linear` is the W8A16 kernel we want
  anyway. Ordered slices: (1) bf16 paged attention, (2) vendor `fp8_pertensor_linear`
  for the FP8 projections, (3) bf16 mixer activations + `causal_conv1d_decode`,
  (4) prefill chunk kernels (`chunk_gated_delta_rule`, `causal_conv1d_varlen`).
  See `OPTIMIZATION.md` "Plan". This supersedes the E1-deprioritization that rested
  on the E2 result: our lm_head GEMV was neutral because its 4-bit LUT unpack is
  arithmetic-heavy, where W8A16 is a trivial per-byte convert (FreeToken measured
  the bf16-widened cuBLAS path as ~54% of their step before W8A16).
- **78** -- `linear` and `lm_head_logits_into` matmul in bf16 (tensor-core, f32
  accumulate) instead of upcasting every weight to f32 per step: tg 4.7 -> 8.8
  tok/s. It binds open work because bf16 cuBLAS GEMM is **shape-dependent** (its
  tiling moves with `M`), which is why decision 80 loosened the shape-invariance
  gates to an argmax-pinned 0.2 bound. Restoring a 1e-3 bound needs fixed-order
  hand kernels that also cover the prefill `M > 1` shape.
- **80** -- the `device_decode_matches_refeed` and `kvcache_cross_request_reuse`
  logit bounds are 0.2 of scale (was 1e-3, f32-SGEMM-calibrated); argmax equality
  is the exact check each still makes. Same property FreeToken's bf16/quantized
  GEMMs have.
- **79** -- the lm_head is resident NVFP4 with a dense GEMV kernel (`Head` +
  `DenseGemv`, `kernel/nvfp4_dense_gemv.cubin`), not a widened bf16 matmul. VRAM
  -0.81 GiB, throughput neutral; it is the reusable dense-quant-GEMV pattern and
  its freed VRAM is currently blocked from the cache by the load-time peak.
- **81** -- decode is profiled by ablation (`FT_ABLATE`), not `nsys`/`ncu`.
  Post-bf16 bs=1: attention ~29%, head ~17%, MoE ~17%, GDN ~15%, rest ~30%; a
  latency/launch-bound step, so byte cuts are secondary to fusing and to the
  bf16 attention kernel (item 14).
- **70** -- the cross-request reuse gate drives the wired path on the real
  checkpoint directly (`tests/kvcache_cross_request_reuse.rs`), because
  `generation` exposes no way to observe a request's reused length. It is the
  end-to-end counterpart of FreeToken's `test_hybrid_radix.py`. Validated on the
  CPU backend in the sandbox; the same body runs on the target GPU via
  `auto_device`.
- **69** -- the `hybrid_radix` wiring commits at two boundaries only: prompt end
  (`finished=false`, a COW snapshot donated so decoding continues from it) and
  finish (`finished=true`, the live slot donated zero-copy). Pressure is the
  eviction trigger: `reserve` reclaims pages via `evict_full`; snapshot
  allocation reclaims GDN slots via `evict_mamba`. The page and state pools are
  independent, so no partitioning is needed. The two-boundary rule is extended by
  decision 71, which adds a `finished=false` commit at every prefill chunk
  boundary (still no mid-decode commit).
- **71** -- prefill is chunked and snapshots each chunk boundary. The generation
  loop feeds the prompt in `max_prefill_length` chunks: a non-final chunk runs
  `Engine::run_prefill_cached` (no sample, no RNG draw, so a chunked run matches a
  whole-prompt run under sampling), `commit(finished=false)` snapshots the
  boundary, and the request re-queues ahead of fresh work; only the final chunk is
  sampled. `open_cache` realigns `Req.prefilled` to `cache.cached()` after
  adoption. Repeated non-finished commits advance `reused` without freeing a page,
  so mid-prompt prefixes are reusable. The no-cache reference path stays
  single-shot (it must re-feed the whole prefix anyway).
- **72** -- the FTW reader is `pread` (`FileExt::read_at`), not mmap, and uses
  `O_DIRECT` when the shard filesystem accepts it (buffered fallback on tmpfs /
  network mounts). Measured on the 3.35 GiB dense set: cold read 13.6 s (mmap
  page-in) vs 6.4 s (buffered pread) vs 2.06 s (O_DIRECT, disk-bound at the raw
  ~1.6 GB/s); warm is a wash (mmap 374 ms vs pread 295 ms). O_DIRECT also keeps
  the dense set and expert banks out of the page cache. Cost: a warm restart
  re-reads from disk (~2 s vs ~0.3 s). The reader handles `O_DIRECT` alignment
  internally (aligned scratch, `DIRECT_CHUNK` blocks) because `read_range` gives
  no alignment guarantee; `memmap2` is dropped. `madvise(Sequential)` made mmap
  worse (~47 s), so it is not a fix. Zero-copy mmap and an O_DIRECT-dense /
  mmap-expert hybrid are recorded as experiments in section 8.
- **74** -- function/tool calling is in scope on `/v1/chat/completions` (accept
  `tools`/`tool_choice`, render through the checkpoint's chat template, stream
  `tool_calls`, accept `role: "tool"`), so agentic clients (opencode) can drive
  the model. It is not a new endpoint (`/v1/responses` is for Codex, not
  opencode) and not Anthropic (decision 38); reasoning stays out of scope. Next
  feature; see `DONE.md`.
- **75** -- the expert-staging copy kernel is vectorized. One program per
  `(bank, row, segment)` with a scalar row index per program, so each 16 KiB
  segment is a contiguous run that Triton emits as 16-byte streaming loads
  (`.cg`/`.cs`); grid `(6, 128, 64)`, constexprs `NUM_BANKS`/`SEG_I32`. Replaces
  the flat-byte gather (`GROUPS`/`STEPS`/`BLOCK_BYTES`). Decode tg 0.9 -> 4.7
  tok/s; the copy is now ~6% of decode, so decoding is plan+GEMV-bound (item 9).
- **76** -- FreeToken `offload` on the same GPU/FTW does 22.5 tok/s at 512 slots
  and 30.3 tok/s at auto (1900 slots) in 6.85-7.05 GiB; we do 4.7 tok/s in
  7.9 GiB. We are 4.8-6.4x slower and fit a ~3.7x smaller cache, so both the
  compute path and the GPU memory budget are open. Run recipe in `DONE.md`.
- **73** -- the gated single-request throughput smoke (`tests/throughput_smoke.rs`)
  measures pp ~34 tok/s and tg ~0.9 tok/s on the RTX 5060 Laptop; the staging
  copy turned out to be ~81% of decode (decision 75), not PCIe. Floor is loose
  (a printer, not a gate).
- **68** -- the `hybrid_radix` domain core (`HybridRadixIndex`, dual refcounts,
  tombstones, deepest-live-snapshot match, dual eviction) and
  `LinearStateSlabs::copy_slot` landed first; the generation-loop wiring landed
  with decision 69.
- **65** -- the radix prefix cache needs `hybrid_radix` GDN snapshot donation.
  KV-only reuse is zero for a 30-GDN/10-attention tower, so radix wiring is
  blocked until M5.
- **64** -- KV defaults to bf16 and gathers always return f32. `[kv] dtype`
  selects it; `fp8` is refused until a path exists.
- **66** -- prefill chunks the staged route list instead of falling back to the
  host plan.
- **67** -- prefill streams whole layers, double-buffered over the cache's first
  `2*num_experts` slots, with the next layer's copy on a non-blocking stream
  overlapping the current layer's GEMV (item 8 slice 2). In-layer chunk
  pipelining is rejected.
- The capture/offload contracts (**40**-**61**) are DONE but still bind the
  decode path; see `DONE.md`.

## 8. Ordered backlog (2026-10-15)

The 2026-10-15 progress review's open gaps are now items in section 5, each under
its milestone. This section only records the recommended **order** (by increment,
estimate and dependency). Tier 1 is small, self-contained and testable without the
full checkpoint; Tier 2 is medium and unblocks serving; Tier 3 is the large
performance work.

**Tier 1 -- small, no cross-milestone dependency: DONE (2026-10-15).**
1. Scalar-oracle status comment (Hygiene).
2. One-stream invariant `debug_assert` (Hygiene) -- `ft_get_current_stream`.
3. Gated-test serialization via `serial_test` (Hygiene).
4. Committed-cubin check script (Hygiene) -- `scripts/check-kernels.sh`.
5. `presence_penalty`/`frequency_penalty`/`best_of`/`user` acceptance (Scheduler).

**Tier 2 -- medium, unblocks serving:**
6. KV dtype serving-safe (KV cache + radix) -- **DONE (2026-10-15)**. `[kv] dtype`
   with a bf16 default; measured ~13% logit shift at stable greedy argmax
   (decision 64).
7. Radix prefix cache in the generation loop -- **DONE (2026-10-16)**.
   KV-only reuse is zero value for a 30-GDN/10-attention tower: FreeToken's
   `HybridRadixCache` truncates a match to the deepest node with a **live GDN
   state snapshot**, so without snapshot donation `cached_len = 0`. The domain
   core of the `[opt] hybrid_radix` GDN donation (donate-not-copy, dual refcounts,
   tombstones), the device `copy_slot` primitive, the generation-loop
   `match_req`/`cache_req` wiring with dual-eviction triggers, chunked prefill with
   mid-prefill snapshots, and the gated cross-request reuse oracle are all in
   (decisions 68, 69, 70, 71).

**Tier 3 -- large performance (the only actionable remaining tier):**
8. Prefill MoE path (MoE offload cache) -- **DONE (2026-10-15).** Slice 1
   (decision 66) chunked the device-staged route list; slice 2 (decision 67) adds
   whole-layer streaming with a double-buffered copy/compute overlap at
   `cache_size_slots >= 2*num_experts`, gated by
   `a_whole_layer_prefill_overlap_matches_the_host_plan`.

**Tier 4 -- open gaps found by the 2026-10-16 throughput smoke:**
9. Decode throughput -- **DONE (decisions 75, 78-100).** The staging copy
   was ~81% of decode (tg 0.9 tok/s): vectorizing `_index_copy_multi` took tg
   0.9 -> 4.7, the bf16 GEMM `linear` fix 4.7 -> 8.8, and the decision-82
   kernel program took it from there (see the R-plan closures below). The
   step's current attribution is decision 169 / `OPTIMIZATION.md`.
10. GDN state-slot sizing -- **DONE (decision 91).** The state pool is
    `2 * max_running_requests + 1 (+1 capture padding)`.
11. Server-side batching -- **DONE (decision 92).** One dispatcher worker
    coalesces the queue into one `run_batch`; K=4 aggregate 16.6 -> 26.2 tok/s
    (1.58x); per-request seeds, per-uid streams, and it closed a latent
    concurrent-forward race.
12. VRAM budget planner -- **DONE (decision 90).** `cache_size_slots = "auto"`
    sizes the expert cache from free VRAM after the tower and KV pool; resolves
    2048 slots at the current footprint (the `BLOCK_C` ceiling).
13. Tool-call anchor (agentic) -- **DONE (decision 107).** The end-of-turn
    `commit(finished=true)` donates the whole generated sequence, so a
    multi-turn tool loop only prefills the tool result
    (`tests/tool_call_anchor.rs`).
14. bf16 paged attention -- **DONE (decision 83).** `paged_attention_bf16`; the
    default bf16 KV no longer takes the host gather + SDPA fallback. tg 8.2 ->
    10.3, VRAM 7.1 -> 6.05 GiB.
15. Fused GDN decode kernel -- **DONE (decision 77).** One `gdn_decode` kernel
    per layer; only ~3 ms/token (the recurrence was never the cost; the FP8
    projections were, decision 78).
16. Decode "rest" ~25% -- **OPEN, reframed by decision 169.** The "rest" is now
    measured: the small-kernel tail (norms, router, `ensure_experts`,
    attention, conv) costs ~6-7 ms/step more than FreeToken's equivalent, and
    the cause is launch geometry, not launch count. This is Phase 2 of the plan
    in `OPTIMIZATION.md`.
17. FP8 linear projections -- **DONE (decision 84).** Vendored W8A16
    (`fp8_gemv` split-K at M=1, `fp8_gemm` above); tg 10.3 -> 10.9, VRAM -1.22
    GiB.
18. Dense NVFP4 lm_head GEMV -- **DONE (decision 79).** Resident K-major NVFP4
    head + `nvfp4_dense_gemv`; VRAM -0.81 GiB, throughput neutral
    (arithmetic-bound then; at the read roofline now, decision 160).
19. bf16 mixer activations + fused conv -- **DONE (decisions 86, 87).**
    Throughput neutral; kept for reference parity.
20. Prefill chunk kernels -- **CLOSED (decision 111).** The GDN recurrence is
    0.19 ms/token of prefill; `chunk_gated_delta_rule` cannot move pp. The
    libtorch-level wins (decisions 101-103) and the R10 plan took prefill past
    FreeToken instead.
21. Expert cache growth (E4) -- **DONE (decision 85).** `BLOCK_C` 512 -> 2048.
22. NVFP4 GEMV kernels (routed + head) -- **DONE (decision 89).** Marlin-style:
    `moe_gemm` 29.0 -> 4.2, `head` 12.6 -> 1.06 ms/token; captured tg 10.6 ->
    16.7 at 512 slots.
23. Shared expert stays NVFP4 -- **DONE (decision 93; refined by decision
    166).** Decode runs the packed banks (now the fused two-kernel pair);
    prefill keeps the bf16 weight.
24. Prefill/cache residency -- **DONE (decision 94).** The prefill double
    buffer borrows the `2*E` coldest slots and the decode LRU survives a
    prefill; gated by `a_prefill_retains_the_decode_expert_cache`.

### Post-M9.8a decode gap (R15): all slices closed

Every R15 slice is measured and closed; detail in DONE.md decisions 154-162 and
the retired OPTIMIZATION.md R15. S1 hybrid host fetch rejected (-6.6%;
bandwidth-bound copy vs latency-bound in-kernel reads, decision 154); S2 GDN
block fusion closed (the block is compute: recur 0.51, conv 0.72 ms); S7
shared-expert attribution and S8 fused gated tail: no safe win / -2.5% captured
(decision 155; the S8 lesson -- rank by captured A/B, never by an eager substep
delta -- is a standing measurement rule); S4 fused router + S9 split-K
attention landed, neutral below noise (decision 158) -- re-opened as geometry
levers by decision 169's per-kernel table (`OPTIMIZATION.md` Phase 2); S11
step attribution (decision 160): the expert miss copy is the step; S12
copy/shared-expert overlap landed (+2.4%, decision 161); S3/S13 expert-cache
policy closed by trace + validated simulator (decision 162): no realizable
policy beats strict LRU, capacity is VRAM/`BLOCK_C`-capped, a miss costs 0.125
ms.

### Decode speed plan (decision 82): closed

The vendoring plan completed its slices: bf16 paged attention (decision 83),
W8A16 FP8 projections (84), fused conv + bf16 activations (86, 87); slice 4
(FLA prefill chunks) closed as moot (111). R1/R2 marlin GEMVs (89), R4 auto
cache (90), R5 batching (92), R8.0 grid-stride copy (98) and R9.1 fused
add+RMSNorm (100) took bs=1 tg 8.2 -> 27.7 tok/s; the R15/R18-R24 slices took
it to ~34-36. R3 was withdrawn (a decoder's MoE is the last op of its layer, so
there is nothing to prefetch across layers), R8.4 W8A8 rejected (108), R8.5 fp8
KV rejected (110). The tg-ladder table and slice narrative are in DONE.md
decisions 76-104 and the retired OPTIMIZATION.md. The current standing and the
open plan are at the top of this file and in `OPTIMIZATION.md`.

### Experiments to try (not on the critical path)

- **Zero-copy mmap weights.** `WeightsReader::read_range(off, n, dst)` is
  copy-inherent: it writes into a caller buffer, so even an mmap adapter must
  `memcpy`. Try a port that returns a borrowed `&[u8]` into the mapping (a single
  shard-local range) so the dense `Loader` dequants straight out of the map with
  no intermediate copy. Two blockers: (a) a tensor that spans a shard boundary
  cannot be one slice -- the FTW cuts shards at aligned boundaries and some
  tensors span them; (b) `O_DIRECT` can never be zero-copy. A format tweak (one
  shard per tensor, or a shard-local copy) removes (a). But mmap cold-read cost
  6.6x the O_DIRECT path (decision 72), so this only pays if the saved copy
  dominates -- and the dense `Loader` always transforms (NVFP4/FP8 -> bf16)
  anyway, so the copy is one of several passes.
- **Hybrid reader: O_DIRECT for dense, mmap/buffered for expert streaming.** The
  dense startup load is one-shot and sequential: O_DIRECT is disk-bound and does
  not pollute the page cache (decision 72). Expert slabs are re-read on LRU
  misses across the whole serving lifetime, where a warm page cache could serve
  repeats -- that argues for mmap (or buffered reads) on the expert path only.
  Shape: two `WeightsReader`s chosen per call site (`dense` vs `expert_rows`), or
  one reader with a per-range hint. Measure the expert-miss re-read rate first;
  if the LRU rarely revisits an evicted expert, O_DIRECT-everywhere stays simpler
  and strictly better.
- **Top-N candidates per draft position (multi-path / beam speculation).**
  `spec_decode::step_body` currently asks `draft_rows` for one argmax token per
  position and verifies one `k+1`-row chain. Under greedy verification a path is
  accepted only while its token equals the target argmax, so offering N
  candidates raises per-position coverage from `p_i` to `p_i(N)` (the target
  argmax falls in the draft's top N), but the verify must score every candidate
  path: `N*k` rows for a per-position beam, up to `N^k` for a full tree. With
  measured accept of 2.53-2.76 drafts per k=3 step (decision 186) and a 4-row
  verify already ~115 ms against ~44 ms for one plain token, the extra rows
  must buy more accepted tokens than they cost; at N=2 that is unlikely.
  Measure coverage before building a verify path.
  1. Coverage probe, no verify change: have `draft_forward_inner` return the
     draft's top-N ids and count, on the clean prompt, how often the target's
     argmax at each position is in the draft's top 2 / top 3. If top-2 coverage
     is not near 1.0 on the positions we currently miss, stop.
  2. If it is: add `FERRUM_SPEC_TOPN` so the single-chain arm stays honest.
     Draft N candidates per row, keep the N best chains (beam, not full tree),
     verify their rows in one captured graph, accept the longest trusted prefix
     of the best matching chain under the existing `reject_greedy` and
     `trusted_rows` rules, and commit/rollback only that chain. The router is
     per-row (decision 151) and near-ties trigger a one-row recompute (decision
     184), so more rows also raise margin-hit cost.
  3. Gate: token-identical to plain greedy on every arm; six interleaved
     (A B B A A B) reps of the clean `bench/prompt-clean.txt`, greedy, 128
     tokens, same cache and power cap. Publish only if throughput beats 1.0x;
     a measured no-win goes here and in `DONE.md` rather than being re-chased.
  A cheaper variant, if the full beam cannot pay for itself, is to widen only
  the first position (`N+1` verify rows instead of `k+1`): a wrong first draft
  kills every later row, so that is where a second candidate buys the most.
  This is our own experiment, not a FreeToken trick: the pinned reference drafts
  one token per chained forward (`spec/mtp/proposer.py::propose`) and its radix
  lookahead only guards KV reuse.

### R8 kernel/types plan: closed

All items measured and closed (detail: DONE.md decisions 96-110 and the retired
OPTIMIZATION.md R8/R9): R8.0 grid-stride `index_copy` DONE (decision 98,
`moe_copy` 27.4 -> 9.0 ms, tg +27%); R8.0b bitonic `lru_ensure` and R8.1 fused
router: kernel-faster but captured-neutral below noise, archived (decision 104)
-- re-opened by decision 169 as geometry items, see `OPTIMIZATION.md` Phase 2;
R8.2 fused GDN decode moot (the decision-77 kernel already is that); R8.3
attention closed on a microbench artifact -- re-opened by decision 169's
per-kernel table (0.92 ms/step vs FT's ~0.2); R8.4 W8A8 rejected (decision 108,
breaks the exact argmax); R8.5 fp8 KV rejected (decision 110; size the pool);
R8.6 like-for-like miss measurement DONE (decision 100); R9.1 fused
add+RMSNorm DONE (decision 100, captured tg 25.9 -> 27.7); R9.2 fused GDN tail
rejected (-6.4% captured) and its stash was dropped 2026-11-16 (it patched the
deleted `forward_torch.rs`; the same fusion later landed properly, decisions
174/176). The FreeToken prefill/K=4 baselines are
measured: pp 366.2/725.0, K=4 25.17/11.70 (numbers in `OPTIMIZATION.md`
"Standing measured facts").

The former red gate `kvcache_incremental_decode` is resolved (decision 116): it
is pinned to the CPU backend with the decision-80 argmax bound, because the
cached and re-fed forwards take different bf16 GEMM shapes. The CUDA device path
stays covered by `device_decode_matches_refeed` and `kvcache_cross_request_reuse`.

### R10 prefill plan: closed -- prefill is ahead of FreeToken

All slices landed or measured closed (detail: DONE.md decisions 112-128 and the
retired OPTIMIZATION.md R10): R10.1 chunk 512; R10.2 batched grouped MoE GEMM
(+41% at 517, +80% at 2057, decision 112); R10.3 decode-kernel prefill
attention rejected as a measured regression (-3.8%/-19.4% pp, decision 117; a
revisit needs a batched K/V-sharing kernel); R10.4 fused `norm_in` closed (an
overlap artifact, decision 118); R10.6 production chunk (decision 119, +20.6%
at 2057) + the DMA copy (decision 120, 14.1 GB/s line rate); R10.7 one-chunk
plateau (decision 121, `PREFILL_CHUNK_TOKENS` 2048); R10.8 `BLOCK_N=64`
(decision 122); R10.9 coalesced FP8 GEMM tile (decision 123, +30.3%); R10.10
compacted grid + `BLOCK_M=64` (decision 128). pp stands at **400.9 tok/s at 517
(FT 366.2, 1.10x)** and **958.5 at 2057 (FT 725.0, 1.32x)**. R10.5's leftovers
(host-attention slimming, a batched prefill attention kernel, a captured
prefill step) reopen only on a newly measured pp gap. R12 (decision 145): the
whole-layer stream gates on 1536 routes; image-request TTFT 1.43 -> 0.78 s.
mrope decode wiring DONE (decision 142).

### Closed by the 2026-10-15 pass (kept so they are not re-opened)

- **GPU-resident fp16 global alpha table (`[L*E]`)**: not needed. The globals are
  one of the six `BANKS`, staged into the per-slot device banks by `index_copy`
  alongside packed/scale, so `grouped_moe_staged` reads a real global per
  resident expert.
- **GDN fp32 params (`A_log`, `dt_bias`)**: the FTW stores both as `bfloat16`;
  `load_cudarc` loads them with `bf16_vec` and upcasts to f32 in the GDN math.
  There are no fp32 params to preserve; the f32 dtype belongs to the state
  (`mamba_ssm_dtype`), not the params.
- **Abort handling**: the drain semantics are implemented and now pinned by
  `an_aborted_streaming_request_drains_its_in_flight_forward_and_frees_cache_pages`.

### Config defaults for the RTX 5060 / 8 GB target

```
max_seq_len = 65536            # floor; KV makes ~200k feasible if prompted
kv_dtype = "bf16"              # [kv] dtype; half of f32, fits the 8 GB target
text_only = false              # true refuses image input (capability switch); the tower is never resident between requests
embed_host = true              # implicit: the 970 MiB bf16 table is pinned host RAM,
                               # with a device fallback if the pin is refused
moe_cache_size_slots = "auto"  # auto sizes from free VRAM (decisions 90, 127); or 256..2048
                               # floor 256; >= 512 enables whole-layer prefill overlap (>= 2*E)
                               # ceiling 2048 (decision 85); 512 MiB reserve
                               # ~2048 slots either way: the vision tower is only
                               # resident during an image pass (decision 157)
max_running_requests = 16      # measured optimum on the 8 GB target; K=32 collapses (decisions 177, 182)
max_prefill_length = 8192
kv_tokens = 16384              # [kv] default; ~320 MiB bf16 pool, sized for K=16 (decision 182)
prefill_overlap = true         # needs cache_size_slots >= 512; streams only at >= 1536 routes (decision 145)
device_staging = true          # false: skip the ~17 GiB pinned host banks (benchmark-only, slower misses)
[spec] num_steps = 2           # mtp default; the measured full-wall optimum (decision 206)
cuda_graph = false             # parked: warns and stays eager on cudarc
```
