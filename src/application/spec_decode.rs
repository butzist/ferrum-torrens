// The speculative decode step: draft k tokens, verify them against the target,
// accept the greedy prefix, commit exactly those rows and hand the emitted
// tokens back.
//
// The step is written against the domain ports only (`CachedModel`, `KvCache`),
// so the accept/commit/rollback bookkeeping is unit-tested with mocks and the
// device path is the same code.
//
// Labels: a draft row labelled `p` consumes the token at `p + 1` plus the hidden
// at `p`, and answers the token at `p + 2`. A verify step at cached length `s`
// therefore runs rows `s .. s + k` (the pending token, then the drafts), and
// row `j` answers the token at `s + j + 1`.

use crate::domain::kvcache::{CachedModel, KvCache, KvcacheError, SequenceCache};
use crate::domain::model::ForwardInput;
use crate::domain::spec::{reject_greedy, topn_probe, trusted_rows};

/// Re-exported from the domain so the port can name it in `draft_prefill`'s
/// result without the domain depending on this crate.
pub use crate::domain::kvcache::Relay;

/// How far a row's top-2 gap must exceed the batched-vs-single drift before its
/// argmax is trusted.
///
/// Zero trusts the batch, which is the default: on this checkpoint the drift is
/// order 1 (the routed expert sum dominates and its grouping changes with the
/// row count), so any margin that reliably catches a near-tie also fires on
/// ~30% of steps and a one-row recompute costs more than the batch saves (R14 in
/// OPTIMIZATION.md). Raise it with `FERRUM_SPEC_MARGIN` to trade speed for
/// token-exactness.
pub const TRUST_MARGIN: f32 = 0.0;

/// Measurement only: steps taken, drafts accepted and the wall time of each
/// phase, so a gate can report the accept length and an optimization can see
/// where a step goes. Never read by the engine.
static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ACCEPTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per-phase nanoseconds, collected only with `FERRUM_SPEC_PROFILE=1`.
static DRAFT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VERIFY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COMMIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Commit sub-phases, to decide whether the refresh draft is worth de-serializing.
static GDN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROLLBACK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ONEROW_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REFRESH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How many steps the confidence gate sent to a one-row recompute.
static MARGIN_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// How often each draft position was accepted, so a probe can tell a weak
/// first draft from a chain that only loses its last row.
static DRAFT_HITS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
/// Draft top-N coverage per position: `[raw_steps, top1, top2, top3,
/// prefix_steps, prefix_top1, prefix_top2, prefix_top3]`, where the prefix cut
/// keeps only steps whose earlier drafts were all accepted.
static TOPN_COVERAGE: std::sync::Mutex<Vec<[u64; 8]>> = std::sync::Mutex::new(Vec::new());

/// The per-phase split of the steps since [`reset_stats`], in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Breakdown {
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub commit_ms: f64,
    pub gdn_ms: f64,
    pub rollback_ms: f64,
    pub onerow_ms: f64,
    pub refresh_ms: f64,
}

pub fn breakdown() -> Breakdown {
    let ms = |a: &std::sync::atomic::AtomicU64| {
        a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1_000_000.0
    };
    Breakdown {
        draft_ms: ms(&DRAFT_NS),
        verify_ms: ms(&VERIFY_NS),
        commit_ms: ms(&COMMIT_NS),
        gdn_ms: ms(&GDN_NS),
        rollback_ms: ms(&ROLLBACK_NS),
        onerow_ms: ms(&ONEROW_NS),
        refresh_ms: ms(&REFRESH_NS),
    }
}

/// Steps the confidence gate recomputed alone since [`reset_stats`].
pub fn margin_hits() -> u64 {
    MARGIN_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Per-position accepts since [`reset_stats`]: entry `i` counts the steps where
/// draft `i` was accepted. Indexes past `k` are zero, and the vector is empty
/// until the first step with a draft.
pub fn draft_hits() -> Vec<u64> {
    DRAFT_HITS.lock().expect("draft hits").clone()
}

/// Per-position draft coverage, empty when the probe is off or no step has run.
pub fn topn_coverage() -> Vec<[u64; 8]> {
    TOPN_COVERAGE.lock().expect("top-N coverage").clone()
}

fn record_topn_coverage(tops: &[Vec<u32>], target: &[i64], matched: usize, k: usize) {
    if !topn_probe() {
        return;
    }
    let mut coverage = TOPN_COVERAGE.lock().expect("top-N coverage");
    coverage.resize(k, [0; 8]);
    for (j, ids) in tops.iter().enumerate().take(k) {
        if ids.is_empty() {
            continue;
        }
        let answer = target[j] as u32;
        let hits = [1, 2, 3].map(|n| ids[..ids.len().min(n)].contains(&answer));
        coverage[j][0] += 1;
        for (n, hit) in hits.iter().enumerate() {
            coverage[j][1 + n] += u64::from(*hit);
        }
        if j <= matched {
            coverage[j][4] += 1;
            for (n, hit) in hits.iter().enumerate() {
                coverage[j][5 + n] += u64::from(*hit);
            }
        }
    }
}

fn record_draft_hits(matched: usize, k: usize) {
    let mut hits = DRAFT_HITS.lock().expect("draft hits");
    if hits.len() < k {
        hits.resize(k, 0);
    }
    for (i, hit) in hits.iter_mut().enumerate() {
        if i < matched {
            *hit += 1;
        }
    }
}

/// `(steps, accepted drafts)` since the last [`reset_stats`].
pub fn stats() -> (u64, u64) {
    (
        STEPS.load(std::sync::atomic::Ordering::Relaxed),
        ACCEPTED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn reset_stats() {
    STEPS.store(0, std::sync::atomic::Ordering::Relaxed);
    ACCEPTED.store(0, std::sync::atomic::Ordering::Relaxed);
    TOPN_COVERAGE.lock().expect("top-N coverage").clear();
    for a in [
        &DRAFT_NS,
        &VERIFY_NS,
        &COMMIT_NS,
        &GDN_NS,
        &ROLLBACK_NS,
        &ONEROW_NS,
        &REFRESH_NS,
        &MARGIN_HITS,
    ] {
        a.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    DRAFT_HITS.lock().expect("draft hits").clear();
}

/// One run's synchronized wall clock, in milliseconds from its start.
/// `sample_ms` is the prefill up to the first sampled token, `decode_ms` runs
/// from that token to the last one, and `wall_ms` spans the whole run. The step
/// durations are speculative verify steps only, so a plain arm reports none.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timeline {
    pub sample_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
    pub steps: usize,
    pub step_p50_ms: f64,
    pub step_p90_ms: f64,
}

#[derive(Debug, Default)]
struct TimelineClock {
    start: Option<std::time::Instant>,
    first: Option<std::time::Instant>,
    end: Option<std::time::Instant>,
    steps: Vec<std::time::Duration>,
}

impl TimelineClock {
    fn begin(&mut self, now: std::time::Instant) {
        self.start = Some(now);
        self.first = None;
        self.end = None;
        self.steps.clear();
    }

    fn first_token(&mut self, now: std::time::Instant) {
        if self.start.is_some() && self.first.is_none() {
            self.first = Some(now);
        }
    }

    fn step(&mut self, took: std::time::Duration) {
        if self.start.is_some() {
            self.steps.push(took);
        }
    }

    fn finish(&mut self, now: std::time::Instant) {
        if self.start.is_some() {
            self.end = Some(now);
        }
    }

    fn view(&self) -> Option<Timeline> {
        let (start, end) = self.start.zip(self.end)?;
        let first = self.first.unwrap_or(end);
        let ms = |a: std::time::Instant, b: std::time::Instant| {
            b.saturating_duration_since(a).as_secs_f64() * 1e3
        };
        let per: Vec<f64> = self.steps.iter().map(|d| d.as_secs_f64() * 1e3).collect();
        Some(Timeline {
            sample_ms: ms(start, first),
            decode_ms: ms(first, end),
            wall_ms: ms(start, end),
            steps: per.len(),
            step_p50_ms: percentile(&per, 0.5),
            step_p90_ms: percentile(&per, 0.9),
        })
    }
}

fn percentile(xs: &[f64], q: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[((v.len() as f64 * q) as usize).min(v.len() - 1)]
}

static TIMELINE: std::sync::Mutex<TimelineClock> = std::sync::Mutex::new(TimelineClock {
    start: None,
    first: None,
    end: None,
    steps: Vec::new(),
});

/// Start a run's synchronized timeline; the harness calls this from the
/// generation loop, so prefill and decode share one clock.
pub fn timeline_begin() {
    if profiling() {
        TIMELINE
            .lock()
            .expect("timeline")
            .begin(std::time::Instant::now());
    }
}

/// Mark the first sampled token of the run, which ends prefill.
pub fn timeline_first_token() {
    if profiling() {
        TIMELINE
            .lock()
            .expect("timeline")
            .first_token(std::time::Instant::now());
    }
}

/// Close the run's timeline at the last emitted token.
pub fn timeline_end() {
    if profiling() {
        TIMELINE
            .lock()
            .expect("timeline")
            .finish(std::time::Instant::now());
    }
}

/// The synchronized timeline of the run since [`timeline_begin`], or `None`
/// when `FERRUM_SPEC_PROFILE` is off.
pub fn timeline() -> Option<Timeline> {
    profiling()
        .then(|| TIMELINE.lock().expect("timeline").view())
        .flatten()
}

fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRUM_SPEC_PROFILE").is_some())
}

/// Price the LM head once in a refresh instead of once per committed row.
/// `FERRUM_SPEC_REFRESH_LAST_ONLY=0` keeps the full-head path for A/B.
fn refresh_last_only_flag() -> &'static std::sync::atomic::AtomicBool {
    static FLAG: std::sync::OnceLock<std::sync::atomic::AtomicBool> = std::sync::OnceLock::new();
    FLAG.get_or_init(|| {
        std::sync::atomic::AtomicBool::new(
            std::env::var("FERRUM_SPEC_REFRESH_LAST_ONLY")
                .map(|v| v != "0")
                .unwrap_or(true),
        )
    })
}

pub fn set_refresh_last_only(enabled: bool) {
    refresh_last_only_flag().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

fn refresh_last_only() -> bool {
    refresh_last_only_flag().load(std::sync::atomic::Ordering::Relaxed)
}

fn mark() -> Option<std::time::Instant> {
    profiling().then(std::time::Instant::now)
}

/// Opt-in machine-readable record of what a speculative step proposed, so a
/// probe can compare drafts against another engine at the same cached length.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FERRUM_SPEC_TRACE").is_some())
}

fn trace_line(start: usize, drafts: &[u32], answers: &[u32]) -> String {
    let join = |xs: &[u32]| xs.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    format!(
        "FERRUM_SPECSTEP start={start} drafts={} answers={}",
        join(drafts),
        join(answers)
    )
}

fn since(slot: &std::sync::atomic::AtomicU64, start: Option<std::time::Instant>) {
    if let Some(start) = start {
        slot.fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    #[error("kv cache: {0}")]
    Kv(KvcacheError),
    #[error("verify and commit disagree: {0}")]
    Bookkeeping(String),
}

/// One speculative step. Returns the tokens the target commits, in order, or
/// `None` when there is no room to speculate and the caller must decode plainly.
///
/// The first call for a request is a seed: it verifies the pending token alone
/// (a plain decode step through the verify kernels). A request whose prefill
/// drafted its prompt starts with a relay and skips the seed.
///
/// A row whose top-2 gap is under [`TRUST_MARGIN`] is not trusted: the accepted
/// prefix stops before it and that row is recomputed alone, so the batched
/// verify's rounding cannot change the output on a near-tie.
#[allow(clippy::too_many_arguments)]
pub fn speculative_step(
    model: &dyn CachedModel,
    kv: &dyn KvCache,
    cache: &mut SequenceCache,
    pending: u32,
    start: usize,
    k: usize,
    max_seq_len: usize,
    margin: f32,
    relay: &mut Option<Relay>,
) -> Result<Option<Vec<u32>>, SpecError> {
    // A step that fails part way leaves the cache grown past the tokens it
    // committed, and the caller falls back to a plain step at `cached()`; give
    // those pages back so the fallback starts from the same place.
    let cached_before = cache.cached();
    let clock = profiling().then(std::time::Instant::now);
    let result = step_body(
        model,
        kv,
        cache,
        pending,
        start,
        k,
        max_seq_len,
        margin,
        relay,
    );
    if let (Some(clock), Ok(Some(_))) = (clock, &result) {
        TIMELINE.lock().expect("timeline").step(clock.elapsed());
    }
    if result.is_err() {
        let extra = cache.cached().saturating_sub(cached_before);
        let _ = kv.rollback(cache, extra);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn step_body(
    model: &dyn CachedModel,
    kv: &dyn KvCache,
    cache: &mut SequenceCache,
    pending: u32,
    start: usize,
    k: usize,
    max_seq_len: usize,
    margin: f32,
    relay: &mut Option<Relay>,
) -> Result<Option<Vec<u32>>, SpecError> {
    let vocab = model.params().vocab_size;
    let width = model.params().hidden_size;
    let room = max_seq_len.saturating_sub(start).saturating_sub(1);
    if k == 0 || room < k {
        return Ok(None);
    }

    // The seed: one row, no draft. This is a plain decode step whose answer also
    // hands back the hidden the draft chain starts from.
    if relay.is_none() {
        kv.reserve(cache, 1).map_err(SpecError::Kv)?;
        let (token, hidden) = one_row(model, cache, pending, start, vocab, width)?;
        *relay = Some(Relay {
            hidden,
            first: None,
        });
        return Ok(Some(vec![token]));
    }

    let state = relay.as_mut().expect("checked above");
    let cached_before = cache.cached();
    // A prompt drafted from position zero gives the MTP layer the whole history;
    // without it only the rows this step refreshes hold valid draft K/V.
    let chain_base = if cache.draft_full() {
        0
    } else {
        start.saturating_sub(1)
    };
    let draft_start = mark();
    let mut drafts: Vec<u32> = Vec::with_capacity(k);
    let mut draft_tops: Vec<Vec<u32>> = Vec::with_capacity(k);
    let (mut token, mut hidden) = match &state.first {
        Some((first, hidden, tops)) => {
            drafts.push(*first);
            draft_tops.push(tops.clone());
            (*first, hidden.clone())
        }
        None => (pending, state.hidden.clone()),
    };
    while drafts.len() < k {
        let j = drafts.len();
        let drafted = model
            .draft_rows(cache, &[token], &hidden, start - 1 + j, chain_base)
            .map_err(SpecError::Kv)?;
        draft_tops.push(drafted.top_ids.first().cloned().unwrap_or_default());
        token = *drafted
            .tokens
            .first()
            .ok_or_else(|| SpecError::Bookkeeping("a draft row answered nothing".into()))?;
        hidden = drafted.hidden;
        drafts.push(token);
    }
    since(&DRAFT_NS, draft_start);

    let verify_start = mark();
    let mut rows = Vec::with_capacity(k + 1);
    rows.push(pending);
    rows.extend_from_slice(&drafts);
    kv.reserve(cache, k + 1).map_err(SpecError::Kv)?;
    let out = model
        .verify_cached_greedy(&verify_input(&rows, start, k + 1), cache)
        .map_err(SpecError::Kv)?;
    let have_logits = !out.logits.is_empty();
    if (have_logits && out.logits.len() != (k + 1) * vocab) || out.hidden.len() != (k + 1) * width {
        return Err(SpecError::Bookkeeping(format!(
            "the verify answered {} logits and {} hidden for {} rows",
            out.logits.len(),
            out.hidden.len(),
            k + 1
        )));
    }
    if !have_logits && out.argmax.len() != k + 1 {
        return Err(SpecError::Bookkeeping(format!(
            "the verify answered {} argmax ids for {} rows",
            out.argmax.len(),
            k + 1
        )));
    }
    since(&VERIFY_NS, verify_start);

    let commit_start = mark();
    let drafts64: Vec<i64> = drafts.iter().map(|t| *t as i64).collect();
    let target: Vec<i64> = if have_logits {
        let (target, accepted) = reject_greedy(&out.logits, vocab, &drafts64, k);
        let matched = *accepted
            .first()
            .ok_or_else(|| SpecError::Bookkeeping("no request was rejected over".into()))?;
        record_draft_hits(matched, k);
        if trace() {
            let answers: Vec<u32> = (0..=k).map(|j| argmax(&out.logits, vocab, j)).collect();
            eprintln!("{}", trace_line(start, &drafts, &answers));
        }
        target
    } else {
        record_draft_hits(
            {
                let mut m = 0usize;
                for j in 0..k {
                    if out.argmax[j] == drafts[j] {
                        m += 1;
                    } else {
                        break;
                    }
                }
                m
            },
            k,
        );
        if trace() {
            eprintln!("{}", trace_line(start, &drafts, &out.argmax));
        }
        out.argmax.iter().map(|&t| t as i64).collect()
    };
    let matched = {
        let mut m = 0usize;
        for j in 0..k {
            if target[j] as u32 == drafts[j] {
                m += 1;
            } else {
                break;
            }
        }
        m
    };
    record_topn_coverage(&draft_tops, &target, matched, k);
    // The emitted rows are `0..=matched`; only a trusted prefix of them may come
    // from the batched verify. Without logits we cannot compute margin, so trust
    // the full matched prefix (device argmax path).
    let trusted = if have_logits {
        let _margin = crate::infrastructure::host_profile::span("margin");
        trusted_rows(&out.logits, vocab, matched + 1, margin)
    } else {
        matched + 1
    };
    let margin_hits: u64 = u64::from(trusted <= matched);
    MARGIN_HITS.fetch_add(margin_hits, std::sync::atomic::Ordering::Relaxed);
    let (emit, next_hidden, committed_hiddens) = if trusted <= matched {
        // Keep the rows before the untrusted one, drop the rest, then recompute
        // that row alone: a one-row verify wants the cache to end exactly at its
        // own position.
        let mut emit: Vec<u32> = target[..trusted].iter().map(|t| *t as u32).collect();
        let gdn_start = mark();
        model.commit_verify(cache, trusted).map_err(SpecError::Kv)?;
        since(&GDN_NS, gdn_start);
        let rollback_start = mark();
        kv.rollback(cache, k - trusted).map_err(SpecError::Kv)?;
        since(&ROLLBACK_NS, rollback_start);
        let onerow_start = mark();
        let (token, hidden) = one_row(model, cache, rows[trusted], start + trusted, vocab, width)?;
        since(&ONEROW_NS, onerow_start);
        emit.push(token);
        let mut hiddens = out.hidden[..trusted * width].to_vec();
        hiddens.extend_from_slice(&hidden);
        (emit, hidden, hiddens)
    } else {
        let emit: Vec<u32> = target[..=matched].iter().map(|t| *t as u32).collect();
        let gdn_start = mark();
        model
            .commit_verify(cache, matched + 1)
            .map_err(SpecError::Kv)?;
        since(&GDN_NS, gdn_start);
        let rollback_start = mark();
        kv.rollback(cache, k - matched).map_err(SpecError::Kv)?;
        since(&ROLLBACK_NS, rollback_start);
        let hiddens = out.hidden[..(matched + 1) * width].to_vec();
        let hidden = out.hidden[matched * width..(matched + 1) * width].to_vec();
        (emit, hidden, hiddens)
    };
    debug_assert_eq!(emit.len(), cache.cached() - cached_before);

    // Refresh the draft KV over the committed labels with the *target's*
    // hiddens, so the next chain reads committed bytes instead of a rejected
    // draft's, and carry the last row's answer as the next step's first draft.
    let refresh_start = mark();
    let mut refresh_tokens = Vec::with_capacity(emit.len() + 1);
    refresh_tokens.push(pending);
    refresh_tokens.extend_from_slice(&emit);
    let mut refresh_hidden = Vec::with_capacity((emit.len() + 1) * width);
    refresh_hidden.extend_from_slice(&state.hidden);
    refresh_hidden.extend_from_slice(&committed_hiddens);
    let refreshed = if refresh_last_only() {
        model.draft_rows_last_only(
            cache,
            &refresh_tokens,
            &refresh_hidden,
            start - 1,
            chain_base,
        )
    } else {
        model.draft_rows(
            cache,
            &refresh_tokens,
            &refresh_hidden,
            start - 1,
            chain_base,
        )
    }
    .map_err(SpecError::Kv)?;
    let first_tops = refreshed.top_ids.last().cloned().unwrap_or_default();
    let first = refreshed
        .tokens
        .last()
        .zip(refreshed.hidden.chunks_exact(width).last())
        .map(|(t, h)| (*t, h.to_vec(), first_tops));
    since(&REFRESH_NS, refresh_start);
    since(&COMMIT_NS, commit_start);

    state.hidden = next_hidden;
    state.first = first;
    STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ACCEPTED.fetch_add(matched as u64, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(emit))
}

/// One trusted row at `start`: verify it, commit it and answer its argmax plus
/// the target hidden at `start`. The caller has already grown the cache.
fn one_row(
    model: &dyn CachedModel,
    cache: &mut SequenceCache,
    token: u32,
    start: usize,
    vocab: usize,
    width: usize,
) -> Result<(u32, Vec<f32>), SpecError> {
    let out = model
        .verify_cached_greedy(&verify_input(&[token], start, 1), cache)
        .map_err(SpecError::Kv)?;
    model.commit_verify(cache, 1).map_err(SpecError::Kv)?;
    let id = out
        .argmax
        .first()
        .copied()
        .unwrap_or_else(|| argmax(&out.logits, vocab, 0));
    Ok((id, out.hidden[..width].to_vec()))
}

fn verify_input(ids: &[u32], start: usize, n: usize) -> ForwardInput {
    ForwardInput {
        input_ids: ids.to_vec(),
        positions: (start..start + n).map(|p| p as u32).collect(),
        mrope_positions: None,
        answers: (0..n).collect(),
        image_embeddings: None,
        image_positions: None,
    }
}

fn argmax(logits: &[f32], vocab: usize, row: usize) -> u32 {
    let row = &logits[row * vocab..(row + 1) * vocab];
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::kvcache::SequenceCache;
    use crate::domain::model::ModelParams;
    use crate::domain::spec::set_topn_probe;
    use serial_test::serial;
    use std::sync::Mutex;

    const VOCAB: usize = 8;
    const WIDTH: usize = 4;

    fn params() -> ModelParams {
        ModelParams {
            hidden_size: WIDTH,
            num_layers: 1,
            vocab_size: VOCAB,
            num_experts: 2,
            top_k: 1,
            moe_intermediate_size: 2,
            shared_expert_intermediate_size: 2,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: WIDTH,
            rotary_dim: 0,
            rope_theta: 10_000.0,
            mrope: None,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_value_head_dim: 1,
            linear_num_value_heads: 1,
            linear_conv_kernel_dim: 1,
            gdn_state_recurrent_dtype: crate::domain::weights::DType::F32,
            rms_norm_eps: 1e-6,
            layer_types: vec![crate::domain::model::LayerType::FullAttention],
            max_position_embeddings: 128,
            eos_token_id: 0,
            bos_token_id: 0,
            expert_slot_bytes: 0,
        }
    }

    /// Logits whose argmax is `token` at every row, plus a deterministic hidden
    /// per row so the chain's inputs are observable.
    fn one_hot(token: u32) -> Vec<f32> {
        let mut row = vec![-10.0f32; VOCAB];
        row[token as usize % VOCAB] = 10.0;
        row
    }

    struct FakeSpec {
        params: ModelParams,
        /// The argmax the target answers for each verify row, in call order.
        answers: Mutex<Vec<u32>>,
        /// The drafts the fake draft head proposes, in call order.
        drafts: Mutex<Vec<u32>>,
        verifies: Mutex<Vec<Vec<u32>>>,
        commits: Mutex<Vec<usize>>,
        rows_verified: Mutex<usize>,
        chain_bases: Mutex<Vec<usize>>,
        last_only_calls: Mutex<usize>,
    }

    impl FakeSpec {
        fn new(answers: Vec<u32>, drafts: Vec<u32>) -> Self {
            Self {
                params: params(),
                answers: Mutex::new(answers),
                drafts: Mutex::new(drafts),
                verifies: Mutex::new(Vec::new()),
                commits: Mutex::new(Vec::new()),
                rows_verified: Mutex::new(0),
                chain_bases: Mutex::new(Vec::new()),
                last_only_calls: Mutex::new(0),
            }
        }
    }

    impl crate::domain::model::Model for FakeSpec {
        fn params(&self) -> &ModelParams {
            &self.params
        }
        fn forward(&self, _input: &ForwardInput) -> Vec<f32> {
            Vec::new()
        }
    }

    impl CachedModel for FakeSpec {
        fn verify_cached(
            &self,
            input: &ForwardInput,
            _cache: &SequenceCache,
        ) -> Result<crate::domain::kvcache::VerifyOut, KvcacheError> {
            self.verifies.lock().unwrap().push(input.input_ids.clone());
            let mut answers = self.answers.lock().unwrap();
            let mut logits = Vec::new();
            let mut hidden = Vec::new();
            for _ in 0..input.input_ids.len() {
                let token = if answers.is_empty() {
                    0
                } else {
                    answers.remove(0)
                };
                logits.extend(one_hot(token));
                hidden.extend(std::iter::repeat_n(0.5f32, WIDTH));
            }
            *self.rows_verified.lock().unwrap() += input.input_ids.len();
            Ok(crate::domain::kvcache::VerifyOut {
                logits,
                argmax: Vec::new(),
                hidden,
            })
        }

        fn commit_verify(&self, _cache: &SequenceCache, rows: usize) -> Result<(), KvcacheError> {
            self.commits.lock().unwrap().push(rows);
            Ok(())
        }

        fn draft_ready(&self) -> bool {
            true
        }

        fn draft_rows(
            &self,
            _cache: &SequenceCache,
            tokens: &[u32],
            hiddens: &[f32],
            _from: usize,
            chain_base: usize,
        ) -> Result<crate::domain::kvcache::Drafted, KvcacheError> {
            assert_eq!(hiddens.len(), tokens.len() * WIDTH);
            self.chain_bases.lock().unwrap().push(chain_base);
            let mut drafts = self.drafts.lock().unwrap();
            let mut out = Vec::with_capacity(tokens.len());
            for _ in 0..tokens.len() {
                let t = if drafts.is_empty() {
                    0
                } else {
                    drafts.remove(0)
                };
                out.push(t);
            }
            Ok(crate::domain::kvcache::Drafted {
                hidden: vec![0.25f32; tokens.len() * WIDTH],
                tokens: out,
                top_ids: Vec::new(),
            })
        }

        fn draft_rows_last_only(
            &self,
            cache: &SequenceCache,
            tokens: &[u32],
            hiddens: &[f32],
            from: usize,
            chain_base: usize,
        ) -> Result<crate::domain::kvcache::Drafted, KvcacheError> {
            *self.last_only_calls.lock().unwrap() += 1;
            self.draft_rows(cache, tokens, hiddens, from, chain_base)
        }
    }

    struct FakeKv {
        pool: Mutex<crate::domain::kvcache::PagePool>,
        rollbacks: Mutex<Vec<usize>>,
    }

    impl FakeKv {
        fn new() -> Self {
            Self {
                pool: Mutex::new(crate::domain::kvcache::PagePool::new(1, 1024)),
                rollbacks: Mutex::new(Vec::new()),
            }
        }
    }

    impl KvCache for FakeKv {
        fn begin(&self) -> SequenceCache {
            SequenceCache::new(0)
        }
        fn reserve(&self, cache: &mut SequenceCache, n: usize) -> Result<(), KvcacheError> {
            cache.grow(n, &mut self.pool.lock().unwrap())
        }
        fn end(&self, cache: &mut SequenceCache) {
            cache.release(&mut self.pool.lock().unwrap());
        }
        fn available(&self) -> usize {
            self.pool.lock().unwrap().available()
        }
        fn num_pages(&self) -> usize {
            1024
        }
        fn rollback(&self, cache: &mut SequenceCache, n: usize) -> Result<(), KvcacheError> {
            self.rollbacks.lock().unwrap().push(n);
            cache.truncate(n, &mut self.pool.lock().unwrap());
            Ok(())
        }
    }

    #[test]
    #[serial]
    fn the_seed_step_answers_one_token_and_hands_back_the_hidden() {
        let model = FakeSpec::new(vec![7], vec![]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = None;
        let tokens = speculative_step(&model, &kv, &mut cache, 42, 10, 3, 100, 0.0, &mut relay)
            .expect("seed")
            .expect("room to speculate");
        assert_eq!(tokens, vec![7]);
        assert_eq!(model.commits.lock().unwrap().as_slice(), &[1]);
        assert_eq!(relay.as_ref().unwrap().hidden, vec![0.5f32; WIDTH]);
    }

    #[test]
    #[serial]
    fn a_relay_with_a_first_draft_skips_the_seed_and_uses_it() {
        // k = 3: the relay already carries the first draft, so the step drafts
        // only two more rows instead of three and never takes the seed branch.
        let model = FakeSpec::new(vec![1, 2, 6, 4], vec![2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: Some((1, vec![0.25; WIDTH], vec![1, 1])),
        });
        let tokens = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step")
            .expect("room");
        assert_eq!(tokens, vec![1, 2, 6], "the relay's first draft leads");
        // Only two drafts were supplied (k-1); producing [1, 2, 6] means the
        // relay's pre-carried first draft was used and the seed branch skipped.
        assert!(
            relay.as_ref().is_some_and(|r| r.first.is_some()),
            "the relay keeps carrying a first draft"
        );
    }

    #[test]
    #[serial]
    fn a_partial_accept_commits_the_accepted_rows_and_rolls_back_the_rest() {
        // The draft chain proposes 1, 2, 3; the target answers 1, 2, 6, 4, so
        // the first two drafts hold and the third does not.
        let model = FakeSpec::new(vec![1, 2, 6, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let tokens = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step")
            .expect("room");
        assert_eq!(tokens, vec![1, 2, 6], "pending is not re-emitted");
        assert_eq!(
            model.commits.lock().unwrap().as_slice(),
            &[3],
            "accepted + 1 rows"
        );
        assert_eq!(
            kv.rollbacks.lock().unwrap().as_slice(),
            &[1],
            "one rejected row"
        );
        assert_eq!(*model.rows_verified.lock().unwrap(), 4);
        assert!(
            relay.as_ref().is_some_and(|r| r.hidden.len() == WIDTH),
            "the relay carries the hidden at the last committed label"
        );
    }

    #[test]
    #[serial]
    fn a_full_accept_rolls_back_nothing() {
        let model = FakeSpec::new(vec![1, 2, 3, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let tokens = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step")
            .expect("room");
        assert_eq!(tokens, vec![1, 2, 3, 4]);
        assert_eq!(model.commits.lock().unwrap().as_slice(), &[4]);
        assert_eq!(kv.rollbacks.lock().unwrap().as_slice(), &[0]);
    }

    #[test]
    #[serial]
    fn no_room_falls_back_to_plain_decode() {
        let model = FakeSpec::new(vec![1], vec![]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = None;
        assert!(
            speculative_step(&model, &kv, &mut cache, 9, 99, 3, 100, 0.0, &mut relay)
                .expect("step")
                .is_none()
        );
    }

    #[test]
    #[serial]
    fn refresh_uses_the_last_only_draft_port() {
        set_refresh_last_only(true);
        let model = FakeSpec::new(vec![1, 2, 3, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let _ = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step");
        assert_eq!(
            *model.last_only_calls.lock().unwrap(),
            1,
            "the refresh must enter the port that can skip earlier rows' logits"
        );
    }

    #[test]
    #[serial]
    fn draft_hits_count_each_accepted_position() {
        reset_stats();
        // The first two drafts hold, the third does not.
        let model = FakeSpec::new(vec![1, 2, 6, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let tokens = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step")
            .expect("room");
        assert_eq!(tokens, vec![1, 2, 6]);
        assert_eq!(draft_hits(), vec![1, 1, 0]);
    }

    #[test]
    #[serial]
    fn drafted_prompt_uses_the_full_draft_context() {
        let model = FakeSpec::new(vec![1, 2, 3, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        kv.reserve(&mut cache, 20).expect("grow to the prompt end");
        cache.set_draft_full();
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let _ = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step");
        assert!(!model.chain_bases.lock().unwrap().is_empty());
        assert!(
            model
                .chain_bases
                .lock()
                .unwrap()
                .iter()
                .all(|&base| base == 0)
        );
    }

    #[test]
    #[serial]
    fn an_undrafted_prompt_keeps_the_local_draft_context() {
        let model = FakeSpec::new(vec![1, 2, 3, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        kv.reserve(&mut cache, 20).expect("grow to the prompt end");
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let _ = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step");
        assert!(
            model
                .chain_bases
                .lock()
                .unwrap()
                .iter()
                .all(|&base| base == 19)
        );
    }

    #[test]
    fn trace_line_is_parseable() {
        assert_eq!(
            trace_line(12, &[3, 4, 5], &[3, 4, 9, 7]),
            "FERRUM_SPECSTEP start=12 drafts=3,4,5 answers=3,4,9,7"
        );
    }

    #[test]
    #[serial]
    fn topn_coverage_counts_the_target_argmax_in_each_draft_ranking() {
        set_topn_probe(true);
        reset_stats();
        assert!(topn_coverage().is_empty());
        record_topn_coverage(&[vec![9], vec![1, 9, 3], vec![]], &[9, 3, 6, 7], 2, 3);
        record_topn_coverage(
            &[vec![1, 9], vec![2, 4], vec![6, 5, 1]],
            &[5, 3, 6, 7],
            0,
            3,
        );
        assert_eq!(
            topn_coverage(),
            vec![
                [2, 1, 1, 1, 2, 1, 1, 1],
                [2, 0, 0, 1, 1, 0, 0, 1],
                [1, 1, 1, 1, 0, 0, 0, 0]
            ]
        );
        reset_stats();
        assert!(topn_coverage().is_empty());
        set_topn_probe(false);
    }

    #[test]
    #[serial]
    fn reset_stats_clears_draft_hits() {
        reset_stats();
        let model = FakeSpec::new(vec![1, 2, 3, 4], vec![1, 2, 3]);
        let kv = FakeKv::new();
        let mut cache = SequenceCache::new(0);
        let mut relay = Some(Relay {
            hidden: vec![0.5; WIDTH],
            first: None,
        });
        let _ = speculative_step(&model, &kv, &mut cache, 9, 20, 3, 100, 0.0, &mut relay)
            .expect("step");
        assert_eq!(draft_hits(), vec![1, 1, 1]);
        reset_stats();
        assert!(draft_hits().is_empty());
    }

    #[test]
    fn the_timeline_separates_prefill_from_decode() {
        let base = std::time::Instant::now();
        let mut clock = TimelineClock::default();
        clock.begin(base);
        assert_eq!(clock.view(), None, "an unfinished run has no timeline");
        clock.first_token(base + std::time::Duration::from_millis(120));
        clock.first_token(base + std::time::Duration::from_millis(130));
        clock.step(std::time::Duration::from_millis(10));
        clock.step(std::time::Duration::from_millis(20));
        clock.step(std::time::Duration::from_millis(30));
        clock.finish(base + std::time::Duration::from_millis(220));
        let t = clock.view().expect("finished run");
        assert!(
            (t.sample_ms - 120.0).abs() < 1e-6,
            "the first token ends prefill, not the second: {t:?}"
        );
        assert!((t.decode_ms - 100.0).abs() < 1e-6);
        assert!((t.wall_ms - 220.0).abs() < 1e-6);
        assert_eq!(t.steps, 3);
        assert!((t.step_p50_ms - 20.0).abs() < 1e-6);
        assert!((t.step_p90_ms - 30.0).abs() < 1e-6);
        assert_eq!(percentile(&[], 0.5), 0.0);
    }

    #[test]
    fn a_run_that_samples_nothing_puts_the_whole_wall_in_prefill() {
        let base = std::time::Instant::now();
        let mut clock = TimelineClock::default();
        clock.begin(base);
        clock.finish(base + std::time::Duration::from_millis(5));
        let t = clock.view().expect("finished run");
        assert!((t.sample_ms - 5.0).abs() < 1e-6);
        assert!(t.decode_ms.abs() < 1e-6);
        assert_eq!(t.steps, 0);
    }
}
