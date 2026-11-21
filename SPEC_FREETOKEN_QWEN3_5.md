# FreeToken Qwen3.5 speculative decoding, and how ours compares

This is a code-level analysis of the speculative decoding path that FreeToken
uses for the Qwen3.5 family, followed by a comparison with the MTP path in this
repository. It is deliberately source-first: where the two engines differ, the
document names the mechanism before drawing a performance conclusion.

## 1. Scope and provenance

- Upstream revision: `14119b8cbb8bd0a1e20410d5f1371f2412a6f338`, dated
  2026-11-06, described by git as `v0.2.1-33-g14119b8`. Older notes in this
  repository call this revision "0.2.1"; the SHA is authoritative. The checkout
  lives outside this tree and is not vendored.
- FerrumTorrens revision: `8479124`, the commit that made captured verify
  token-exact and recorded decision 184.
- Model: both paths serve the Qwen3.5 architecture family. The target here is
  `Qwen3.6-35B-A3B-NVFP4`, whose HF `model_type` is `qwen3_5_moe` and whose HF
  architecture label is `Qwen3_5MoeForCausalLM`. FreeToken selects its draft via
  that family's `spec_drafts` entry.
- Performance numbers below are the recorded decision-152, decision-184,
  decision-186 and decision-187 measurements; the raw logs are listed at the end.

The question answered here is why the same idea produces different outcomes:
FreeToken's same-cache MTP was measured at 1.06-1.07x of plain greedy decode on
this card, while our captured MTP was 0.59x before full-history drafting and
~0.87-0.92x after it and batched device reads (decisions 186-187).

## 2. FreeToken's Qwen3.5 MTP path

### 2.1 Selection and configuration

`freetoken.models.register` maps `qwen3_5_moe` to
`freetoken.models.qwen3_5_moe.mtp:Qwen3_5MTPDraft`. The generic MTP proposer is
registered as `mtp` in `freetoken.spec`.

`MTPProposer` declares:

- `default_k = 3`, `max_k = 8`, and `radix_lookahead = True`;
- `tp = 1` only, because near-tied draft argmaxes could otherwise differ across
  ranks;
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
| draft source | HF/GGUF `mtp.*`, FTW explicitly rejected | converter preserves `mtp.*` as `draft.*` plus NVFP4 draft banks; the gated runs use a decision-151 overlay |
| batch width | `k+1` rows per request, batched requests supported | clamped to one greedy, image-free request |
| chain drafting | `k-1` steps in one CUDA graph per batch size; all state on device | a Rust loop calling `draft_rows` once per step, with token/hidden slices crossing host to device |
| draft KV | paged pool on target slots, participates in radix lookahead | one position-indexed bf16 `MhaPool` on the model runtime, 2 KiB/token, single request only |
| prefill relay | `on_prefill` drafts prompt rows | no prompt drafting; the first step is a one-row seed |
| verify | generic target GraphRunner at `k+1` rows; hidden sink on device | one verify graph at `k+1` rows; hidden stashed in a fixed arena and copied to host through `VerifyOut` |
| rejection | `sample_verify` for greedy, top-k, top-p and penalties | greedy-only argmax prefix match, plus optional `trust_margin` one-row recompute |
| GDN commit | fused `gdn_state_replay`, per-row conv-window snapshot | per-row replay through `conv_decode` and `gdn.decode`, two kernel launches per layer per accepted row |
| radix lookahead | radix keys are packed `(t_i, t_{i+1})` pairs | `HybridRadixIndex` tags GDN snapshots with a lookahead token and rejects mismatches |

The mathematical core matches. Both use `embed(t_{p+1})` plus the hidden at
`p`, two Gemma-plus-one pre-fc norms, one full-attention layer with its own KV
and experts, the target LM head, and an accepted prefix of the target's verify
rows. Both leave the live slot untouched while verifying and advance only the
accepted prefix on commit. Both key the prefix cache on the next token because
draft KV at position `p` depends on `t_{p+1}`.

The differences are in orchestration and device residency:

- `application/spec_decode.rs` holds `Relay.hidden` as `Vec<f32>` and
  `Relay.first` as an owned token plus hidden vector. `draft_forward` uploads
  those slices and downloads each row's hidden and argmax. FreeToken's
  `HiddenRelay` is device-resident and never leaves the stream.
- `EngineDecodeGraphs::run_step` stages and launches the verify graph,
  synchronizes the stream, then copies the logits to host. `verify_cached` also
  calls `verify_hidden`, which copies the stashed final-norm hidden to host.
  FreeToken queues one small token/emit copy and overlaps the post-verify draft
  pass with the wait.
- Our draft chain is a sequence of `k-1` separate host-driven forwards. There is
  no equivalent of `ChainGraphs`.
- The verify graph uses a fixed per-runtime dtype arena, stream-order zeroed,
  because dropping real allocations during capture invalidated the graph
  (decision 184). Plain decode keeps the smaller per-graph capture pool. This is
  a capture-safety mechanism, not a FreeToken feature.

## 4. Measured comparison

Both numbers use the decision-151 FTW overlay, k = 3, 2048 expert slots,
captured decode and verify, the clean `bench/prompt-clean.txt` prompt, greedy
sampling and 128 output tokens. The card requested 50 W but enforced 40 W, and
this jail could not change it; the honest condition is 40 W.

| engine | plain tok/s | spec tok/s | ratio | accepted drafts |
|---|---:|---:|---:|---:|
| FreeToken, same-cache reference (decision 152) | ~38.1 | 40.2 | 1.06x | 0.72 of 3 |
| FerrumTorrens (decision 184, four balanced reps) | 25.0 | 14.7 | 0.59x | 1.10 of 3 |
| FerrumTorrens (decision 186, full-history drafting, one rep) | 22.8 | 19.8 | 0.87x | 2.76 of 3 |
| FerrumTorrens (decision 187, batched device reads, two reps) | 23.3-25.3 | 21.4-21.5 | ~0.85-0.92x | 2.76 of 3 |

The decision-186/187 rows are single controlled reps, not order-balanced
ratios; they are token-exact and show the accept-rate fix and a small host-sync
saving, but spec decode is still slower. The
FreeToken row is from the earlier reference measurement, not a fresh run for
this document. Its 1.64x figure from the project README is a different
50%-cache, larger-VRAM point and is not the comparison to use here.

With full-history drafting the phase split (decision 187) is about 4 ms draft,
115 ms verify and 10 ms commit over 34 steps, emitting 3.76 tokens per step.
A verify row is about 29 ms against about 44 ms for a plain token, so the
verify kernel work per row is already cheaper than plain decode; the accepted
prefix is simply just below the exchange threshold. Host profiling shows a
step's 127 ms is ~64 ms GPU sync, ~44 ms `cuGraphLaunch` CPU and only ~7 ms for
all other host work, with the remaining ~1.5 s of the run being prefill. At
k = 2 the trajectory was also exact but 0.67x of plain, with 1.02 of 2 drafts
accepted.

By comparison, decision 152 characterized FreeToken's verify as 3.0x a plain
step for 3.15 emitted tokens, about 0.95x of plain per token. Ours is about 2.6x
a plain step for 2.10 tokens, about 1.25x of plain per token. The difference is
both accept rate and orchestration, not just the cost of the target forward.

## 5. Assessment

The two implementations agree on the algorithm. The performance gap comes from
implementation choices that the source makes visible:

1. **Device residency is the largest structural difference.** FreeToken's relay,
   draft chain and post-verify pass exchange hidden states on device. Ours
   transfer hidden vectors and argmaxes through host memory at every chain step
   and copy the verify hiddens to host before acceptance.
2. **Capture coverage differs.** FreeToken captures the `k-1` chained draft
   steps and the target verify in the same graph pool. Ours captures only the
   target verify; the draft chain is host-driven.
3. **Batching differs.** FreeToken can amortize a verify and a chain graph over
   several requests. Our spec path clamps to one request.
4. **Commit differs.** FreeToken commits GDN state with one fused replay kernel
   plus a conv-window row copy. Ours replays each accepted row through two
   launches per linear layer.
5. **Accept rate is lower here, but the code does not prove why.** Ours accepts
   0.37 per proposed draft against FreeToken's 0.72. Chain KV bounds, the
   absence of prompt drafting and numerical differences are plausible
   contributors; the measurements do not separate them. Treating any one of
   them as the cause would be speculation.

In fairness the other direction: our path has a stricter tested exactness
contract. At the measured lengths under capture, spec and plain greedy tokens
matched exactly, and the `trust_margin` mechanism exists to recompute a near-tie
one row at a time. FreeToken's real MTP drifted from its own greedy run at about
token 10 in decision 152, and its upstream verify-contract test uses an oracle
draft with a two-ulp near-tie tolerance. That does not make our engine faster,
but it is a real difference in what each project claims to guarantee.

## 6. What would have to change

A serious attempt to close the gap would have to address the whole step, not one
kernel:

- keep the relay hidden, draft tokens and post-verify hidden on the device;
- capture the draft chain, or at least remove the per-row hidden/token D2H;
- avoid the full verify-hidden host copy by doing acceptance and the pick on
  device;
- make the GDN commit a batched replay rather than a per-row launch sequence;
- then re-measure accept rate, because the current 1.10/3 cannot amortize even a
  perfectly efficient four-row verify.

None of these is queued work. Decision 184 records the current result as a
measured negative, and decision 152 records why the FreeToken number is only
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
- `src/infrastructure/decode_graph.rs`, `src/infrastructure/cudarc.rs` and
  `src/application/registry.rs` - capture strategies.
- `DONE.md` decisions 151, 152 and 184; `OPTIMIZATION.md` R14b and the decision
  184 section.
- Measurement logs: `/tmp/opencode/spec-ab2048-r1.log` through
  `/tmp/opencode/spec-ab2048-r4.log`, `/tmp/opencode/spec-k2-2048.log`, and the
  earlier decision-152 reference logs referenced from `DONE.md`.
