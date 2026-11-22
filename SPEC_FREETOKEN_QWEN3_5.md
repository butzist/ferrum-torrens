# FreeToken Qwen3.5 speculative decoding, and how ours compares

This is a code-level analysis of the speculative decoding path that FreeToken
uses for the Qwen3.5 family, followed by a comparison with the MTP path in this
repository. It is deliberately source-first: where the two engines differ, the
document names the mechanism before drawing a performance conclusion.

## 1. Scope and provenance

- Upstream revision: `14119b8cbb8bd0a1e20410d5f1371f2412a6f338`, dated
  2026-11-06, described by git as `v0.2.1-33-g14119b8`. Older notes in this
  repository call this revision "0.2.1"; the SHA is authoritative. It is not
  vendored: this analysis reads a local untracked checkout at
  `.model-cache/bench/FreeToken` (read-only; never edit or commit it).
- FerrumTorrens revision: `3ac68c3` (device argmax verify readback). The
  original analysis was written at `8479124`, the commit that made captured
  verify token-exact and recorded decision 184; the 2026-11-22 update folds in
  decisions 186-187, the MTP FTW harness and
  `bench/spec-benchmark-profile-2026-11-22.md`.
- Model: both paths serve the Qwen3.5 architecture family. The target here is
  `Qwen3.6-35B-A3B-NVFP4`, whose HF `model_type` is `qwen3_5_moe` and whose HF
  architecture label is `Qwen3_5MoeForCausalLM`. FreeToken selects its draft via
  that family's `spec_drafts` entry.
- Performance numbers below are the recorded decision-152, decision-184,
  decision-186 and decision-187 measurements plus the 2026-11-22 bench/profile
  session; the raw logs are listed at the end.

The question answered here is why the same idea produces different outcomes:
FreeToken's MTP was measured at 1.06-1.07x of plain greedy decode same-cache
over HTTP, 1.67x through the offline API at 1072 slots and 1.104x at 384 slots,
while our captured MTP was 0.59x before full-history drafting, ~0.87-0.92x
after it and batched device reads (decisions 186-187, 2048 slots), and 0.845x
at the 384-slot MTP-FTW harness (2026-11-22).

## 2. FreeToken's Qwen3.5 MTP path

### 2.1 Selection and configuration

`freetoken.models.register` maps `qwen3_5_moe` to
`freetoken.models.qwen3_5_moe.mtp:Qwen3_5MTPDraft`. The generic MTP proposer is
registered as `mtp` in `freetoken.spec`.

`MTPProposer` declares:

- `default_k = 3`, `max_k = 8`, and `radix_lookahead = True`;
- no dummy weights and no FTW checkpoint as the draft source. At this revision
  `adjust_config` explicitly rejects an FTW draft path because FTW conversion
  drops `mtp.*`.

The engine derives `decode_rows_per_req = speculative_num_steps + 1`. Every
per-request decode allowance, the dummy request, attention metadata, linear
state scratch and graph batch sizes use that width. A speculative decode step is
therefore a normal verify-shaped batch, not a special path bolted onto decode.

### 2.2 The draft layer

`Qwen3_5MTPDraft` is one full-attention Qwen3.5 decoder layer with its own MoE.
Its math is:

    x = fc(cat(norm_embed(embed(t_{p+1})), norm_hidden(h_p)))
    x = one decoder layer over draft KV at position p
    hidden' = mtp_norm(x)

The proposer applies the target's LM head to `hidden'` and takes the argmax. It
shares the target's token embedding and LM head, and builds its MoE as a
resident fused layer, never as the target's offloaded experts.

The draft has its own KV pool, created over the target's slot ids and page size,
with `num_speculative_tokens = k`. The extra provisional positions are why the
radix cache keys a committed position `i` by the pair `(t_i, t_{i+1})`: a draft
KV row written for one next token must not be reused when the next token differs.

### 2.3 Per-request relay state

`HiddenRelay` holds three device tensors indexed by page-table row:

- `hidden`: the draft hidden the next proposal starts from;
- `d1`: the first draft token that hidden predicts;
- `carry`: the target hidden that closes a prefill chunk.

`MTPProposer.on_prefill` drafts the prompt's positions during prefill, using the
target's final hidden per prompt row, and relays the final row's draft hidden and
first draft token. So the first decode step already has a draft; there is no
separate seed step.

### 2.4 One decode step

The scheduler and `SpecRunner` split one step as follows:

1. `Scheduler._prepare_batch` widens each request by `k` provisional positions,
   allocates pages, and calls `spec.propose_into`. The comment in the scheduler
   is explicit that drafts run on the GPU while the host builds the rest of the
   batch metadata.
2. `propose_into` reads `relay.d1` and `relay.hidden`, writes the first draft,
   then runs `k-1` chained draft forwards. Each chained step embeds the previous
   draft token, uses the previous draft hidden as the stand-in for the target
   hidden, stores K/V at its own position, and takes the shared LM-head argmax.
3. When `k > 1` and the attention backend supports it, `ChainGraphs` captures the
   `k-1` chained steps as one CUDA graph per batch size. Its only host inputs are
   each request's table row, entry position and mrope delta; positions, page
   table gathers and attention metadata are derived on the device inside the
   graph. Padded rows point at the dummy request so they cannot write real KV.
4. `SpecRunner.verify_step` reads `[pending, d1..dk]` from the token pool, installs
   a `_VerifySink`, and runs one target forward over `bs * (k+1)` rows. In the
   captured case the target's GraphRunner is already built with
   `rows_per_req = k+1` and `phase = "verify"`; the sink copies the final-norm
   hidden into a persistent device buffer so a replay writes it too.
5. `reject` calls `Sampler.sample_verify` on all verify rows. With argmax drafts
   this is prefix matching; with sampling it preserves the chain-rejection
   distribution, including per-row top-k, top-p and frequency/presence penalties
   that count earlier drafts as provisionally committed. `emitted` is the number
   of leading drafts that matched.
6. The host copy of `[out, emitted]` is queued on the engine stream with an
   event. `proposer.post_verify` runs immediately after the copy is queued,
   while the drain waits only on that event.
7. `post_verify` runs the draft layer once more over all `k+1` verify rows, using
   the target's verify hiddens as the previous hidden and the target's sampled
   tokens as labels. It selects the row at the accepted boundary, then stores
   that draft hidden and its argmax back into `relay`. This both refreshes draft
   KV with committed bytes and prepares the next step's `d1`.
8. The drain commits the accepted tokens, rolls back the rejected KV tail, and
   calls `Engine.commit_verify`. That calls
   `LinearVerifyScratch.commit`, which uses a fused `gdn_state_replay` kernel to
   advance the live recurrent state from stashed per-row inputs and restores the
   conv window that ends at the last accepted row.

All of the relay, draft-chain and post-verify hidden values stay on the GPU. The
only D2H copy in the verify step is the small `[out, emitted]` block, and its
event lets the draft's post-verify work overlap the wait.

### 2.5 What FreeToken actually tests

`tests/spec/test_rejection.py` checks greedy prefix matching, draft-aware row
penalties and per-request sampling params. `tests/spec/test_verify_contract.py`
compares a speculative run with a plain greedy run on tiny models, with graphs on
and off, for qwen3_5 with both `fa` and `triton` backends. It uses an `oracle`
proposer, not the real MTP head, and allows a disagreement only when the two
tokens are top-2 and their logits are within two fp16 ulps; it also requires at
least half of all output positions to be compared directly.

That is a meaningful kernel/contract test, but it is not a claim that a real
Qwen3.5 MTP run is token-identical to greedy over a long prompt. Decision 152
measured a real-MTP divergence from FreeToken's own greedy output at about token
10 on this card.

## 3. The FerrumTorrens path

The same six ideas are present, but arranged differently.

| stage | FreeToken qwen3_5 MTP | FerrumTorrens MTP |
|---|---|---|
| draft source | HF/GGUF `mtp.*`, FTW explicitly rejected | converter preserves `mtp.*` as `draft.*` plus NVFP4 draft banks; the gated runs load the MTP FTW directly (the decision-184 era used a decision-151 overlay) |
| batch width | `k+1` rows per request, batched requests supported | clamped to one greedy, image-free request |
| chain drafting | `k-1` steps in one CUDA graph per batch size; all state on device | a Rust loop calling `draft_rows` once per step, with token/hidden slices crossing host to device |
| draft KV | paged pool on target slots, participates in radix lookahead | one position-indexed bf16 `MhaPool` on the model runtime, 2 KiB/token, single request only |
| prefill relay | `on_prefill` drafts prompt rows | since decision 186 the prompt is drafted full-history (`draft_prefill`, `chain_base = 0`); the one-row seed remains for prefixes that were not drafted (adopted or image) |
| verify | generic target GraphRunner at `k+1` rows; hidden sink on device | one verify graph at `k+1` rows; logits argmaxed on device since `3ac68c3` (`argmax_last_f32`, one sync), hidden stashed in a fixed arena and copied to host through `VerifyOut` |
| rejection | `sample_verify` for greedy, top-k, top-p and penalties | greedy-only argmax prefix match, plus optional `trust_margin` one-row recompute |
| GDN commit | fused `gdn_state_replay`, per-row conv-window snapshot | per-row replay through `conv_decode` and `gdn.decode`, two kernel launches per layer per accepted row; the draft refresh pass rides in the same commit phase |
| radix lookahead | radix keys are packed `(t_i, t_{i+1})` pairs | `HybridRadixIndex` tags GDN snapshots with a lookahead token and rejects mismatches |

The mathematical core matches. Both use `embed(t_{p+1})` plus the hidden at
`p`, two Gemma-plus-one pre-fc norms, one full-attention layer with its own KV
and experts, the target LM head, and an accepted prefix of the target's verify
rows. Both leave the live slot untouched while verifying and advance only the
accepted prefix on commit. Both key the prefix cache on the next token because
draft KV at position `p` depends on `t_{p+1}`.

The differences are in orchestration and device residency:

- `application/spec_decode.rs` still holds `Relay.hidden` as `Vec<f32>` and
  `Relay.first` as an owned token plus hidden vector. `draft_rows` uploads
  those slices, reads each call's hidden block back with one device sync, and
  argmaxes the draft head on the host over one batched `[n, vocab]` readback
  (`FERRUM_SPEC_BATCH_HEAD`). The captured verify no longer copies logits to
  the host at all: `3ac68c3` argmaxes on device (`argmax_last_f32`), syncs
  once, and reads the `[k+1, hidden]` hidden block on that same sync. What
  still crosses host <-> device every step is the relay itself. FreeToken's
  `HiddenRelay` is device-resident and never leaves the stream.
- Our draft chain is a sequence of `k-1` separate host-driven forwards. There is
  no equivalent of `ChainGraphs`.
- The verify graph uses a fixed per-runtime dtype arena, stream-order zeroed,
  because dropping real allocations during capture invalidated the graph
  (decision 184). Plain decode keeps the smaller per-graph capture pool. This is
  a capture-safety mechanism, not a FreeToken feature.

## 4. Measured comparison

Two measurement points exist and they are not comparable with each other; both
are recorded here. All rows: clean `bench/prompt-clean.txt`, greedy, k = 3, 128
output tokens, captured decode and verify, 40 W enforced.

**Point 1: 2048 expert slots, decision-151 FTW overlay (decisions 184-187).**
Our harness tok/s here is `128 / full generate wall`, prefill included.

| engine | plain tok/s | spec tok/s | ratio | accepted drafts |
|---|---:|---:|---:|---:|
| FreeToken, same-cache reference (decision 152, HTTP) | ~38.1 | 40.2 | 1.06x | 0.72 of 3 |
| FreeToken, offline API at 1072 slots (decision 185, 1 rep) | 21.93 | 36.60 | 1.67x | 0.96 of 3 |
| FerrumTorrens (decision 184, four balanced reps) | 25.0 | 14.7 | 0.59x | 1.10 of 3 |
| FerrumTorrens (decision 186, full-history drafting, one rep) | 22.8 | 19.8 | 0.87x | 2.76 of 3 |
| FerrumTorrens (decision 187, batched device reads, two reps) | 23.3-25.3 | 21.4-21.5 | ~0.85-0.92x | 2.76 of 3 |

The decision-186/187 rows are single controlled reps, not order-balanced
ratios; they are token-exact and show the accept-rate fix and a small host-sync
saving, but spec decode is still slower. The FreeToken 1.06x row is the
earlier HTTP reference; the 1.67x row is the offline API at 1072 slots. The
1.64x figure from the project README is a different 50%-cache, larger-VRAM
point and is not a comparison to use here.

At this point the phase split (decision 187) was about 4 ms draft, 115 ms
verify and 10 ms commit over 34 steps, emitting 3.76 tokens per step, and host
profiling put a step's 127 ms at ~64 ms GPU sync, ~44 ms `cuGraphLaunch` CPU
and ~7 ms other host work, with ~1.5 s of prefill outside the step timers. At
k = 2 the trajectory was exact but 0.67x of plain, with 1.02 of 2 drafts
accepted. Decision 152 characterized FreeToken's verify as 3.0x a plain step
for 3.15 emitted tokens (0.95x per token); decision 184's ours was 2.6x a
plain step for 2.10 tokens (1.25x per token).

**Point 2: 384 expert slots, MTP FTW
(`.model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw`), 2026-11-22 session.** The
harness pins `FERRUM_TEST_SLOTS=384` (leaves room for the draft's 433 MiB
resident bank). FreeToken was run through `spec_qualify.py` with
`moe_cache_size=384` (expert slots, auto off), serial expert load, bf16,
graph bs 1, triton attention.

| engine | plain | spec | ratio | accept | window |
|---|---:|---:|---:|---:|---|
| FreeToken (1 rep) | 23.40 tok/s | 25.84 tok/s | 1.104x | 95/99 = 0.960 | decode window (`predicted_per_second`) |
| FerrumTorrens (6 interleaved reps, `3ac68c3` vs `98422ba`) | 15.87 tok/s | 13.40 tok/s | 0.845x | 92/105 = 0.876, per-position [34, 32, 26] | full generate wall, prefill included |

The windows differ and must not be mixed (the session report's "25.84 vs
13.40" line mixes them). Derived decode-only: a ~42.4-42.7 ms plain step on
both engines (single FT rep, parity, unattributed); our spec step is
187.7 ms/step (draft
3.84 / verify 175.1 / commit 8.79, verify 93.3% of phase ms) against
FreeToken's ~148.9 ms/step over 33 steps, i.e. **FreeToken's whole spec step
costs less than our verify phase alone**. Break-even at this point is
`plain_step x tokens_per_step` = ~155 ms/step: we are ~33 ms over, FreeToken is
~17 ms under.

FreeToken's ratio is itself cache-size dependent (1.67x at 1072 slots, 1.104x
at 384): a starved cache multiplies the verify's miss copy by the k+1-row
union working set, and speculation only pays when that union fits. Our 384-slot
point additionally sits below the 512-slot prefill-overlap threshold, so
target prefill regressed to the chunked LRU path (2598 ms at 442 tokens, 170
tok/s, against 335.6 tok/s at the canonical 2048-slot standing).

## 5. Assessment

The two implementations agree on the algorithm. The performance gap comes from
implementation choices that the source makes visible:

1. **Device residency.** FreeToken's relay, draft chain and post-verify pass
   exchange hidden states on device. Ours has closed the largest readback (the
   verify logits are argmaxed on device with one sync since `3ac68c3`, and the
   per-row hidden/logit copies are batched since decision 187), but the relay
   itself still crosses host <-> device every chain call, and the verify hidden
   block still lands on the host before the next draft is seeded.
2. **Capture coverage differs.** FreeToken captures the `k-1` chained draft
   steps and the target verify in the same graph pool. Ours captures only the
   target verify; the draft chain is host-driven.
3. **Batching differs.** FreeToken can amortize a verify and a chain graph over
   several requests. Our spec path clamps to one request.
4. **Commit differs.** FreeToken commits GDN state with one fused replay kernel
   plus a conv-window row copy, overlapped with the readback event. Ours
   replays each accepted row through two launches per linear layer and runs the
   draft refresh pass in the same phase.
5. **Accept rate is close now, not closed.** Decision 184's 0.37 per proposed
   draft against FreeToken's 0.72 was the accept-rate gap; decision 186's
   full-history draft KV fixed it to 0.876 against FreeToken's 0.960 (2026-11-22
   arms, same prompt). Our conditional per-position accepts are 0.971 / 0.941 /
   0.812, so the third draft is the residual. Six percent fewer tokens per step
   is second-order next to the verify step cost.
6. **The verify step is now the whole gap.** At matched nominal 384 slots,
   FreeToken's entire spec step (~148.9 ms/step, derived) costs less than our
   verify phase alone (175.1 ms/step). Our verify inherits the plain-decode
   per-row profile four times over (per-miss copy 143 vs 127 us, the
   decision-151 per-row router mandate, ~1000-node verify graph vs ~800), and
   at a starved cache the copy scales with the k+1-row union working set, which
   is why both engines' spec ratio falls as the cache shrinks (theirs 1.67x at
   1072 slots, 1.104x at 384).

In fairness the other direction: our path has a stricter tested exactness
contract. At the measured lengths under capture, spec and plain greedy tokens
matched exactly, and the `trust_margin` mechanism exists to recompute a near-tie
one row at a time. FreeToken's real MTP drifted from its own greedy run at about
token 10 in decision 152, and its upstream verify-contract test uses an oracle
draft with a two-ulp near-tie tolerance. That does not make our engine faster,
but it is a real difference in what each project claims to guarantee.

## 6. What remains to change

The 2026-11-22 measurements moved three of the original five items into the
"done or measured flat" column: the per-row verify readback is batched and
argmaxed on device (`3ac68c3`), the per-row prefill/draft readback is batched
(decision 187), and prompt drafting exists (decision 186, which is what closed
the accept-rate gap). What is left, in the order the numbers now point at:

- the verify step itself: composition unattributed at the current standing (no
  CUPTI trace of the captured verify step, no verify-step host profile, no
  misses/step recorded with the 2026-11-22 numbers);
- the standing point: 384 slots starves the k+1-row union working set and
  disables prefill overlap; decisions 184-187 measured 2048. Pin one standing
  before judging any lever, and measure FreeToken at the same slots;
- the GDN commit as a batched replay (one fused multi-row kernel per layer)
  instead of a per-row launch sequence, plus overlapping the refresh pass;
- the relay on device, or at least the chain reading it without a host
  round trip per call;
- the draft chain captured, as FreeToken's `ChainGraphs` does;
- the third draft position's 0.812 conditional accept (top-N-per-draft-position
  beam, gated behind the coverage probe).

None of this is queued implementation work. Decision 184 records the
measured negative, `OPTIMIZATION.md` Phase S holds the ordered plan and the
stop condition, and decision 152 records why the FreeToken HTTP number is only
1.06x at the same cache.

## 7. Qualification harness

`scripts/freetoken_probe/spec_qualify.py` and its wrapper
`scripts/freetoken_probe/spec_qualify.sh` make the upstream checks reproducible
without vendoring or editing FreeToken. The wrapper runs one model-loading
process at a time under `prlimit --as=68719476736`, uses
`bench/prompt-clean.txt`, greedy sampling, k = 3 and equal expert-cache slots in
both arms. The script has two modes:

- `mtp`: separate plain and spec processes drive FreeToken's offline `LLM` API.
  The result carries exact output token ids (not just text), the scheduler's
  `ReqStats.finish` timings and draft counters, and a summarizer that refuses to
  mark a throughput ratio publishable unless every plain/spec trajectory is
  token-identical.
- `contract`: runs the pinned checkout's own
  `tests/spec/test_verify_contract.py` for qwen3_5. This is the small-model
  target-side gate: the drafts come from the test's oracle proposer, not the
  real MTP head.

Reproduce the contract gate with the external checkout and HF snapshot:

```sh
FREETOKEN_REF=/tmp/opencode/FreeToken \
FREETOKEN_MODEL=/path/to/hf/Qwen3.6-35B-A3B-NVFP4 \
FREETOKEN_PYTHON=/tmp/opencode/FreeToken/.venv/bin/python \
FERRUM_PROBE_OUT=/tmp/opencode/freetoken-spec-contract \
FERRUM_PROBE_MODE=contract \
bash scripts/freetoken_probe/spec_qualify.sh
```

Switch to `FERRUM_PROBE_MODE=mtp` (the default) for the real-MTP arms; `FERRUM_PROBE_SLOTS`,
`FERRUM_PROBE_TOKENS`, `FERRUM_PROBE_K` and `FERRUM_PROBE_REPS` control the
protocol. The venv recipe is the one in `DONE.md` decision 152.

Results at the pinned revision:

- Contract mode with filter `qwen3_5 and triton and False` passed:
  `1 passed, 5 deselected in 13.07s`. The capture-on variant of the same test
  was also attempted and failed with `CUDA driver error: out of memory` from
  `cuMemAddressReserve` during graph capture, so this jail's default filter
  excludes it. That failure is an environment limit, not a FreeToken result.
- The real-MTP arms completed once with the same-cache protocol (1072 slots,
  k = 3, 128 tokens, clean prompt, greedy, 40 W actual cap) and **all 128 token
  ids matched exactly**. Plain 21.93 tok/s, spec 36.60 tok/s, **1.67x**, accept
  95 of 99 drafts (0.960). This is a different execution path from decision
  152's HTTP-server measurement (38.1 / 40.2, 1.06x, 0.72 accept): the harness
  drives the offline `LLM` API and its `attention_backend=auto` resolves to
  `triton`, whereas the server arm's settings are not pinned in decision 152.
  The two are not directly comparable; both are valid measurements of their
  respective paths. Decision 152 remains the authoritative server reference.
  Two protocol deviations were required on this jail: the address-space cap was
  96 GiB (`FERRUM_PROBE_AS=100663296000`) because the default 64 GiB cap fails
  expert-bank mmap with `ENOMEM` at 21-24 GiB `MemAvailable`, and an explicit
  low-memory override accepted a 23.4 GiB start. `NVCC_APPEND_FLAGS=-allow-unsupported-compiler`
  was needed for tvm-ffi JIT because the devshell's gcc 16 is newer than the
  12.9 CUDA headers accept. No token row exists from the earlier 64 GiB
  attempts; they failed before prefill.
- Only one rep was run (not order-balanced), so the 1.67x is a single-run
  observation, not a stable ratio. The harness supports `FERRUM_PROBE_REPS=N`
  for order-balanced A/B when the memory gate permits.
- A second point was taken on 2026-11-22 against the local checkout
  `.model-cache/bench/FreeToken` (`14119b8`, torch 2.14.1+cu130): 384 expert
  slots (`moe_cache_size=384`, auto off), k = 3, 128 tokens, clean prompt,
  greedy, serial expert load, bf16, graph bs 1, triton attention, 96 GiB
  address cap. All 128 token ids matched exactly (the same ids our spec
  harness emits). Plain 23.40 tok/s, spec 25.84 tok/s, **1.104x**, accept
  95/99 (0.960). Caveats: single rep, `tok_s` is the scheduler's
  `predicted_per_second` (the decode window: first sampled token to last
  committed token, divided by n-1 steps), which is a different convention from
  our harness's full-generate-wall tok/s. Read together with the 1072-slot
  point, the pair brackets FreeToken's own cache-size sensitivity: 1.67x at
  1072 slots, 1.104x at 384. Raw arms and summary:
  `/tmp/opencode/ft-apples-2026-11-22/` (`plain-r1.json`, `spec-r1.json`,
  `summary.json`, `*-mem.csv`).

Logs: `/tmp/opencode/freetoken-spec-contract-r1/contract.log`,
`/tmp/opencode/freetoken-spec-qualify-r1/plain-r1.log` (failed 64 GiB attempt),
and `/tmp/opencode/spec-qualify-r5-wrapper.log` (successful 96 GiB arms). Raw
arms and summary: `/tmp/opencode/freetoken-spec-qualify-r5/`.

## 8. Sources

Upstream, at `14119b8`:

- `python/freetoken/models/register.py` - family-to-draft mapping.
- `python/freetoken/models/qwen3_5_moe/mtp.py` - MTP layer and weight loading.
- `python/freetoken/spec/mtp/proposer.py` - relay, chain, prefill and
  post-verify passes.
- `python/freetoken/spec/mtp/chain_graph.py` - captured draft chain.
- `python/freetoken/spec/runner.py` - verify step order.
- `python/freetoken/spec/rejection.py` and `python/freetoken/engine/sample.py` -
  rejection sampling.
- `python/freetoken/kvcache/linear_state_pool.py` - verify scratch and fused GDN
  commit.
- `python/freetoken/scheduler/scheduler.py` and
  `python/freetoken/engine/engine.py` - batch preparation, graph capture and
  drain.
- `tests/spec/test_rejection.py` and `tests/spec/test_verify_contract.py` - the
  upstream contract tests.

FerrumTorrens:

- `src/application/spec_decode.rs` - the step loop and accept/commit bookkeeping.
- `src/domain/spec.rs` - greedy rejection and the trust margin.
- `src/application/generation.rs` and `src/application/engine.rs` - wiring and
  the one-request clamp.
- `src/models/qwen3_6/forward_cudarc.rs` and `src/models/qwen3_6/load_cudarc.rs`
  - draft weights, draft forward, verify and commit.
- `src/infrastructure/cuda_moe.rs` - the verify's union expert fetch
  (`ensure_experts` dedups first occurrences, then one `copy_missing` per
  layer).
- `src/infrastructure/decode_graph.rs`, `src/infrastructure/cudarc.rs` and
  `src/application/registry.rs` - capture strategies.
- `DONE.md` decisions 151, 152, 184, 185, 186, 187 and 194;
  `OPTIMIZATION.md` (canonical standing, speculative standing and Phase S).
- `bench/spec-benchmark-profile-2026-11-22.md` - the 2026-11-22 session this
  document's second measurement point comes from.
- Measurement logs: `/tmp/opencode/spec-ab2048-r1.log` through
  `/tmp/opencode/spec-ab2048-r4.log`, `/tmp/opencode/spec-k2-2048.log`,
  `/tmp/opencode/ab-apples-2026-11-22.log` (the 6-rep `3ac68c3` vs `98422ba`
  A/B) and the earlier decision-152 reference logs referenced from `DONE.md`.
