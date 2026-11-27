# FreeToken Qwen3.5 speculative decoding, and how ours compares

This is a source-level comparison of FreeToken's Qwen3.5 MTP path and the MTP
path in FerrumTorrens. It records the algorithm, the measured-history audit,
and the improvements worth trying. Performance conclusions are scoped to their
actual prompts and configurations; the ordered experiment plan and PP/PG
recommendations live in `OPTIMIZATION.md`.

The 2026-11-27 update reviewed code and arithmetic only. It did not run a
benchmark, a profiler or a model-loading test.

## 1. Scope and provenance

- FreeToken: `14119b8cbb8bd0a1e20410d5f1371f2412a6f338`
  (`v0.2.1-33-g14119b8`), read from the untracked checkout at
  `.model-cache/bench/FreeToken`. That checkout is not vendored or edited.
- FerrumTorrens: `99c2e0fd1da0507b9e079f34d5e49f3747689de3`.
- Model: `Qwen3.6-35B-A3B-NVFP4`, whose HF family is `qwen3_5_moe`.
- Historical evidence: decisions 151-152 and 184-209 in `DONE.md`, and
  `bench/spec-benchmark-profile-2026-11-22.md`. The `/tmp/opencode` raw logs
  cited by those reports were absent at this review, so the numbers below are
  historical reports rather than independently replayed results.

The short version is:

1. Both engines use the same basic exact-target-verify algorithm.
2. Our NVFP4 draft bank makes MTP fit beside a 2048-slot target cache, which
   FreeToken's resident draft cannot do at the recorded setting.
3. Our best reported point is k=2 at 0.955x plain full-wall throughput on one
   cold prompt. That is close, not a win and not a general impossibility proof.
4. The largest measured verify defects have already been fixed. The next
   useful work is measurement repair, k=1 and speculation-off control, prompt
   relay initialization, and only then new memory or long-context work.

## 2. FreeToken's Qwen3.5 MTP path

### 2.1 Configuration and draft

`freetoken.models.register` maps the family to
`models/qwen3_5_moe/mtp:Qwen3_5MTPDraft`; `MTPProposer` has `default_k = 3`,
`max_k = 8` and `radix_lookahead = True`. This revision rejects an FTW draft
source because its converter drops `mtp.*`.

The draft is one full-attention decoder layer with its own MoE:

```text
x = fc(cat(norm_embed(embed(token at p+1)), norm_hidden(target hidden at p)))
hidden' = mtp_norm(one decoder layer over draft KV at position p)
d_next = argmax(target_lm_head(hidden'))
```

It shares the target embedding and LM head. `with_resident_moe` forces the
draft experts resident on the GPU rather than using the target's offload
cache. Draft KV uses the target request slot ids and includes provisional
speculative positions. Radix entries therefore key a position by
`(token[i], token[i+1])`: draft KV at `i` depends on the next token.

### 2.2 One step

1. `propose_into` reads `relay.d1` and `relay.hidden`, writes d1, then runs
   k-1 chained draft forwards. The previous draft hidden stands in for the
   unavailable target hidden at an unverified position. `ChainGraphs` can
   capture those chain steps.
2. `SpecRunner.verify_step` runs the ordinary target forward over
   `[pending, d1..dk]`, with `k+1` rows per request. A verify sink keeps every
   row's final-norm hidden on device.
3. `reject` performs greedy prefix matching, or distribution-preserving
   rejection for sampled requests. The host copy of `[out, emitted]` is queued
   with an event.
4. `post_verify` starts after that copy is queued. It runs the draft over all
   k+1 verify rows using target hiddens and sampled labels, selects the row at
   the accepted boundary, computes the LM head only on that picked row, and
   stores its draft hidden and d1 in the device relay. The drain overlaps this
   work with its event wait.
5. The drain commits the accepted prefix, rolls back rejected KV and invokes
   `LinearVerifyScratch.commit`. `gdn_state_replay` advances recurrent state
   over the accepted prefix and a row-indexed copy restores the corresponding
   conv window.

`on_prefill` drafts the prompt's rows, stores the final draft hidden and d1 in
the relay, and therefore enters the first decode step with a proposal already
available. Relay, chain and post-verify hidden values remain on device.

### 2.3 Exactness scope

Upstream's tiny-model verify-contract tests use an oracle proposer and allow a
near-tie exception within two fp16 ULPs. They are useful target-side contract
tests, not proof that a real long MTP run is token-identical to plain greedy.
Decision 152 recorded a real-MTP divergence around token 10; the later offline
runs at 1072 and 384 slots reported 128/128 exact ids. These observations are
not contradictory: different trajectories and near-ties produce different
results.

## 3. FerrumTorrens today

The current path has the same mathematical core but a different memory and
orchestration layout.

| stage | FreeToken | FerrumTorrens |
|---|---|---|
| draft source | HF/GGUF `mtp.*`; FTW rejected | converter preserves `draft.*` and quantizes draft experts to NVFP4 |
| draft experts | resident layer | separate 256-expert, 433 MiB resident bank |
| default k | 3 | 2 |
| batch | multiple requests supported | one greedy, image-free request |
| prefill relay | final draft hidden + d1 installed | `draft_prefill` returns `()`; a one-row target seed is still required |
| prompt draft KV | full prompt, with prefix reuse | full-history K/V seeded; adopted target prefixes fall back to local draft context |
| chain | optional `ChainGraphs`, device state | host-driven `draft_rows`, host `Vec<f32>` relay |
| draft attention | paged chain/extend backends | native full-history gather + causal SDPA |
| verify | generic target graph at k+1 rows | captured verify, device argmax + one sync |
| target router | batched | per row to match one-row routing numerics |
| GDN commit | fused state replay + conv-window copy | fused `gdn_replay` + accepted conv-window copy |
| refresh | all k+1 rows, head only on picked row | committed rows only, head only on last row |
| dense verify tiles | upstream kernels | small-M FP8 and paged-attention tiles for 2..16 rows |
| rejection | greedy and sampling | greedy prefix match; optional one-row trust-margin recompute |

### 3.1 Improvements already landed

Full-history prompt KV fixed the early accept-rate failure. Batched reads and
device argmax removed readback overhead without a resolved wall win. The fused
GDN replay and last-row refresh head reduced commit work. Seed-only prefill
removed the discarded full prompt draft layer. Small-M FP8 and attention
tiles removed the largest measured verify padding. k=2 then beat k=3 by
removing one verify row and its expert-union pressure.

Our refresh is cheaper in one respect than FreeToken's: it redrafts only the
committed prefix, while FreeToken's static verify-shaped refresh runs all k+1
rows. Both compute the draft LM head only at the relayed boundary.

### 3.2 Differences that still matter

1. **The prefill relay is missing.** `speculative_step` takes its
   `relay.is_none()` branch and runs a one-row target verify before actual
   speculation. FreeToken does not pay that seed. A two-pass prompt seed can
   store all K/V, run the full draft only on the last prompt row, and install
   its hidden and d1. This is a concrete untried improvement, not another
   readback micro-optimization.
2. **Current k=2 verify cost is not attributed.** The old k=3 CUPTI trace was
   copy-dominated, but S3 tiles and k=2 changed the step. It is invalid to
   carry the old 60.5 ms copy number forward and choose memory work from it.
3. **Draft attention scales by gathering.** `draft_attention` gathers native
   KV from `chain_base` to the current row and calls causal SDPA on every
   chain/refresh call. At full history this is O(context) device traffic per
   call. FreeToken attends to its draft pool directly. This matters more at
   2k/8k contexts than at 442 tokens.
4. **Warm-prefix draft reuse is absent.** A target prefix adoption leaves
   `draft_full` unset, so the next chain uses only local context. FreeToken
   keeps draft KV under radix lookahead. Agentic multi-turn workloads need
   their own measurement; cold-prompt conclusions do not cover them.
5. **The per-row target router is an exactness cost, not an accidental one.**
   Batched router rounding changed expert selection and tokens on Ornith in
   decision 151. Removing it merely to imitate FreeToken changes the numerical
   contract. A future fixed-order batched implementation must prove per-row
   equivalence before it can be a performance candidate.
6. **Host relay and chain capture are lower priority.** FreeToken keeps these
   on device, but our draft phase is a small share and the device-relay
   experiment was flat. Do not start here unless the new profile makes draft
   or host time larger than the exchange deficit.
7. **Batched speculation is separate.** FreeToken can amortize draft and
   verify over requests; our implementation clamps to one. Batched spec may
   improve aggregate serving through expert-miss dedup, but it cannot answer
   the bs=1 exchange question.

## 4. Audit of the recorded measurements

### 4.1 Best Ferrum point

The current default was measured on the clean 442-token prompt, greedy, 128
outputs, 2048 target slots, captured, with S6 enabled:

| k | spec wall | spec tok/s | plain tok/s | ratio | evidence |
|---|---:|---:|---:|---:|---|
| 3 | 5.37 s combined median | 23.85 | 25.5-25.7 | about 0.928-0.935x | two mirrored six-rep A/Bs |
| 2 | **5.235 s combined median** | **24.45** | 25.5-25.7 | **0.955x** | same campaigns, 12/12 paired wins |

The k=2 versus k=3 result is strong for this trajectory. It is not evidence
that k=1 cannot win elsewhere, that 512-token generation loses, or that warm
prefixes behave the same way. The k=3 profile also contains a documentation
error: 373 + 3359 + 253 = 3985 ms, not the recorded 3945 ms.

### 4.2 FreeToken's offline numerator bug

`spec_qualify.py::normalize_row` computes:

```python
predicted_per_second = predicted_n / (predicted_ms / 1000)
```

FreeToken's server instead uses:

```python
predicted_per_second = (predicted_n - 1) / (predicted_ms / 1000)
```

The raw `ReqStats.finish` API returns `predicted_n` and `predicted_ms`; the
probe, not upstream `ReqStats`, introduced the discrepancy. Ratios between
same-length token-exact arms remain valid because the factor cancels.
Absolute rates and derived step costs need correction:

| point | plain tok/s | spec tok/s | ratio | spec ms/verify step |
|---|---:|---:|---:|---:|
| 1072 slots, 33 steps | 21.75 | 36.32 | 1.67x | 105.97 |
| 384 slots, 33 steps | 23.22 | 25.64 | 1.104x | 150.11 |

These values are arithmetic corrections to rounded historical reports, not
new runs. At 384 the old 42.7/148.9 ms values become about 43.07/150.11 ms.
The statement that FreeToken's whole spec step cost less than our historical
175.1 ms verify still holds, but it is not a matched-config benchmark.

### 4.3 Comparisons that were not apples-to-apples

- Our harness hard-codes f32 KV and 4096 tokens. The FreeToken probe used bf16
  and very different KV allocations. Equal expert-slot counts alone do not
  match memory or attention work.
- Our tok/s is `128 / full generation wall`; FreeToken's is a post-first-token
  window. Neither absolute rate can be substituted into the other window.
- S6 made draft prefill asynchronous, so subtracting its 2 ms host timer does
  not create a valid decode window. Use synchronized phase timestamps.
- Most FreeToken reference points are single reps with different paths and
  settings. They do not form a controlled cache-response curve. Winning at
  384 and 1024 directly contradicts the old claim that its advantage exists
  only at a cache size this card cannot reach.
- The 1024-slot fp16 control removes more capacity than the draft dtype delta
  requires. The k=2 acceptance ceiling still makes fp16 unattractive on this
  trajectory, but the recorded memory rationale was too strong.

### 4.4 The rule that decides future knobs

The decision quantity is committed-token latency, not accept rate alone and
not verify time alone:

```text
p = plain decode ms / plain steps
s = spec decode ms / spec steps
e = post-prefill output tokens / spec steps

spec wins iff s / e < p
```

Accepted drafts per step is `e - 1`. Conditional per-position acceptance is
needed to model other k values; a single aggregate accept rate is not enough.
`OPTIMIZATION.md` contains the full formula and a corrected S7 arithmetic
example.

## 5. What to improve, in order

The detailed gates and pseudocode are in `OPTIMIZATION.md` Phase S-next.

1. **Repair the measurement harness.** Correct N-1, expose and print KV
   config, record verify-step counts and synchronized phase walls, reject
   config mismatches, and preserve raw artifacts durably.
2. **Baseline k = 0, 1, 2, 3 at 128 and 512 outputs.** Use bf16 KV and the
   current tiles. k=1 is the cheapest missing knob. Attribute current k=2
   copy/compute/host cost before choosing memory work.
3. **Install the prompt relay.** Seed prompt K/V, run only the last full draft
   row, return it from `draft_prefill`, and initialize `Relay.first`. Gate on
   token equality because the first target row now sees batched verify
   rounding.
4. **Add speculation-off control, then dynamic k only if justified.** Compare
   wall ms per committed token against a plain EMA with hysteresis. Accepting
   that the controller disables spec on the clean prompt is a valid outcome.
5. **Only if copy still dominates, rebalance draft/target memory.** Trace
   unique draft experts before implementing D < 256 resident draft caches.
   Separate fixed-slot algorithm comparisons from best-fit VRAM comparisons.
   A larger BLOCK_C is an experiment, not a settled prohibition.
6. **For long or agentic workloads, address draft KV directly.** Replace
   full-history gather with paged draft attention and measure warm-prefix
   draft KV reuse. Chain capture follows only if draft/host time is now large.
7. **Evaluate batched spec on aggregate serving.** Keep `K*(k+1) <= 16` for
   the existing tiles, report union misses and the cache cliff, and never
   present the result as a bs=1 win.
8. **Consider non-FreeToken proposers where they fit.** An n-gram or
   prompt-lookup proposer can reuse exact target verify with no draft bank or
   draft forward. It is worth testing only on structured/repetitive workloads
   where its coverage can beat MTP's memory and compute cost.

Do not reopen direct expert-union prefetch, fp16 draft, top-N beam, four-row
shared expert, readback, or grouped-GEMV tuning without new evidence. The
closed experiments remain useful negative results; they are just not universal
proof that speculation cannot pay.

## 6. Qualification harness and sources

`scripts/freetoken_probe/spec_qualify.py` and `.sh` drive separate plain/spec
processes and require exact token ids for a publishable ratio. Contract mode
runs upstream's tiny-model target-side test. The 2026-11-27 cleanup landed
N-1 throughput, verify-step/per-step metrics and config-mismatch rejection in
the summarizer; `tests/engine_spec_generate.rs` now exposes KV dtype/token
knobs and prints the parsed config and resolved slots. The same cleanup records
a synchronized sample/decode wall and per-step p50/p90 and defaults probe
artifacts to `bench/results/`. `tests/draft_host_oracle.rs` now pins the host
draft against the device draft (shared path, routed banks, and the routed
kernel on the port's captured rows) and fixed the draft's dropped shared
expert (decision 212). One model-loading process at a time and the repository
memory caps remain mandatory.

Upstream sources at `14119b8`:

- `python/freetoken/models/qwen3_5_moe/mtp.py`
- `python/freetoken/spec/mtp/proposer.py`
- `python/freetoken/spec/mtp/chain_graph.py`
- `python/freetoken/spec/runner.py`
- `python/freetoken/kvcache/linear_state_pool.py`
- `python/freetoken/scheduler/scheduler.py`
- `python/freetoken/server/generation.py`
- `tests/spec/test_rejection.py` and `test_verify_contract.py`

FerrumTorrens sources:

- `src/application/spec_decode.rs` - chain, seed, accept, commit and refresh.
- `src/domain/spec.rs` and `src/domain/kvcache.rs` - rejection and port
  contracts.
- `src/application/generation.rs` - prefill, decode and relay wiring.
- `src/models/qwen3_6/forward_cudarc.rs` - draft attention, verify, GDN replay
  and draft prefill.
- `src/application/registry.rs` - resident draft bank and target cache sizing.
- `src/infrastructure/cuda_moe.rs` and `python/ferrum_kernel/offload.py` -
  verify expert-union dedup and device LRU.
- `tests/engine_spec_generate.rs` and `tests/cudarc_spec_verify.rs` - gated
  correctness/performance harnesses.
- `DONE.md` decisions 151-152, 184-209 and 210; `OPTIMIZATION.md` for the
  audited numbers, ordered experiments and overall PP/PG recommendations.
