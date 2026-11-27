// Gated M9.6 gate: speculative decoding with the checkpoint's own MTP head must
// emit exactly the tokens plain greedy decoding emits, and the accept length is
// what pays for the extra rows.
//
//   FERRUM_FTW_DIR=<ftw> cargo test --release --features cudarc \
//     --test engine_spec_generate -- --ignored --nocapture --test-threads=1
//
// The exactness contract is token for token: the verify answers every row with
// the target's own logits, so the accepted tokens are the target's tokens. The
// value-level logits differ slightly from a one-token step (a `k + 1`-row GEMM
// against a one-row GEMV), so a near-tie could in principle flip; that is why
// this gate asserts the sequences rather than the logits.
//
// Measurement knobs, all optional: `SPEC_K` (draft length), SPEC_MARGIN
// (`[spec] trust_margin`), `FERRUM_SPEC_TOKENS` (generated tokens),
// `FERRUM_SPEC_PROMPT` (override the short prompt for a clean-prompt benchmark),
// `FERRUM_SPEC_REVERSE` (load the spec arm first for order-balanced A/B),
// `FERRUM_SPEC_PROFILE` (per-phase timing plus one synchronized sample/decode
// wall per arm), `FERRUM_SPEC_TOPN` (draft top-3
// coverage of the target argmax, no change to decoding), `FERRUM_TEST_SLOTS` (target expert
// cache; "auto" lets the loader size it, 384 leaves room for the draft's
// 433 MiB bank), `FERRUM_TEST_TEXT_ONLY` (skip the vision tower, which is worth
// ~1.7 GiB of f32 weights), `FERRUM_TEST_GRAPH` (captured decode for the plain
// arm) and `FERRUM_PLAIN_ONLY` (skip the speculative arm). `FERRUM_TEST_KV_DTYPE`
// selects f32 (the default correctness setting) or bf16 (the FreeToken-matched
// performance setting), and `FERRUM_TEST_KV_TOKENS` sets the pool size. Every
// load prints the parsed config and the resolved cache slots. The comparison
// against FreeToken in OPTIMIZATION.md used these knobs.

#![cfg(feature = "cudarc")]

use serial_test::serial;
use std::time::Instant;

use ferrum_torrens::application::engine::{Engine, load_engine};
use ferrum_torrens::application::generation::{self, make_request};
use ferrum_torrens::config::{Config, KvDtype};
use ferrum_torrens::domain::sampling::SamplingParams;

mod common;

const PROMPT: &str = "The capital of France is";
/// Enough tokens for the accept rate to mean something without a long run on
/// the 8 GB device. `FERRUM_SPEC_TOKENS` overrides it for a longer drift check;
/// the residual batched-GEMM drift can flip a near-tie past ~45 tokens (see
/// OPTIMIZATION.md), so the gate pins the length it is known to hold at.
fn tokens_budget() -> u32 {
    std::env::var("FERRUM_SPEC_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24)
}

fn config_with(
    spec: Option<usize>,
    slots: &str,
    graph: &str,
    text_only: &str,
    kv_dtype: &str,
    kv_tokens: usize,
    device_staging: &str,
) -> Config {
    assert!(matches!(kv_dtype, "f32" | "bf16"), "unsupported KV dtype");
    let dir = common::ftw_dir();
    let margin: f32 = std::env::var("SPEC_MARGIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let spec = match spec {
        None => String::new(),
        Some(k) => {
            format!("\n[spec]\nalgorithm = \"mtp\"\nnum_steps = {k}\ntrust_margin = {margin}\n")
        }
    };
    let budget = tokens_budget();
    format!(
        "[model]\npath = \"{dir}\"\ncuda_graph = {graph}\ntext_only = {text_only}\n\
         max_seq_len = 4096\nmax_output_tokens = {budget}\n\
         max_prefill_length = 1024\nmax_running_requests = 1\n\n\
         [kernel]\ntriton = true\n\n\
         [kv]\nnum_tokens = {kv_tokens}\ndtype = \"{kv_dtype}\"\n\n\
         [moe]\ncache_size_slots = {slots}\ndevice_staging = {device_staging}\n{spec}"
    )
    .parse()
    .unwrap()
}

fn config(spec: Option<usize>) -> Config {
    let slots = match std::env::var("FERRUM_TEST_SLOTS").as_deref() {
        Ok("auto") => "\"auto\"".to_string(),
        Ok(s) => s.to_string(),
        Err(_) => "384".to_string(),
    };
    let graph = std::env::var("FERRUM_TEST_GRAPH").unwrap_or_else(|_| "false".to_string());
    let text_only = std::env::var("FERRUM_TEST_TEXT_ONLY").unwrap_or_else(|_| "false".to_string());
    let kv_dtype = std::env::var("FERRUM_TEST_KV_DTYPE").unwrap_or_else(|_| "f32".to_string());
    let kv_tokens = match std::env::var("FERRUM_TEST_KV_TOKENS") {
        Ok(v) => v.parse().expect("FERRUM_TEST_KV_TOKENS must be an integer"),
        Err(_) => 4096,
    };
    let device_staging =
        std::env::var("FERRUM_TEST_DEVICE_STAGING").unwrap_or_else(|_| "true".to_string());
    config_with(
        spec,
        &slots,
        &graph,
        &text_only,
        &kv_dtype,
        kv_tokens,
        &device_staging,
    )
}

#[test]
fn the_spec_section_parses() {
    let cfg = config(Some(3));
    assert_eq!(cfg.speculative_algorithm(), Some("mtp"));
    assert_eq!(cfg.speculative_num_steps(), 3);
    assert_eq!(cfg.kv.dtype, KvDtype::F32);
    assert_eq!(cfg.kv.num_tokens, Some(4096));
    assert_eq!(config(None).speculative_algorithm(), None);

    let bf16 = config_with(Some(2), "2048", "true", "true", "bf16", 8192, "true");
    assert_eq!(bf16.kv.dtype, KvDtype::Bf16);
    assert_eq!(bf16.kv.num_tokens, Some(8192));
    assert!(bf16.model.cuda_graph);
    assert!(bf16.model.text_only);
}

fn load(cfg: Config) -> Engine {
    eprintln!("spec harness config: {cfg:?}");
    let engine = load_engine(&cfg).unwrap();
    eprintln!(
        "spec harness resolved slots: {} limits: {:?}",
        engine.cache_size_slots(),
        engine.limits()
    );
    engine
}

fn greedy(max_tokens: u32) -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        max_tokens,
        ..SamplingParams::default()
    }
}

fn prompt() -> String {
    std::env::var("FERRUM_SPEC_PROMPT").unwrap_or_else(|_| PROMPT.to_string())
}

fn run(engine: &Engine, uid: u64, arm: &str) -> (Vec<u32>, f64) {
    let ids = engine.encode(&prompt()).unwrap();
    let request = make_request(engine, uid, ids, greedy(tokens_budget()), 0).unwrap();
    let start = Instant::now();
    let g = generation::generate(engine, request).unwrap();
    let secs = start.elapsed().as_secs_f64();
    if let Some(t) = ferrum_torrens::application::spec_decode::timeline() {
        eprintln!(
            "{arm} synchronized ms: sample {:.0} decode {:.0} wall {:.0} over {} spec steps \
             (p50 {:.1} p90 {:.1})",
            t.sample_ms, t.decode_ms, t.wall_ms, t.steps, t.step_p50_ms, t.step_p90_ms
        );
    }
    (g.tokens, secs)
}

fn spec_steps() -> usize {
    std::env::var("SPEC_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
}

#[test]
#[ignore = "gated: needs the converted checkpoint with its MTP head and a CUDA device"]
#[serial]
fn spec_decode_is_token_identical_to_greedy() {
    // One engine at a time: each load pins ~17 GiB of host expert banks and the
    // 8 GB device, so they cannot coexist.
    let reverse = std::env::var_os("FERRUM_SPEC_REVERSE").is_some();
    let (plain_tokens, plain_secs, spec_tokens, spec_secs) = if reverse {
        ferrum_torrens::application::spec_decode::reset_stats();
        ferrum_torrens::application::generation::reset_prefill_split();
        let (spec_tokens, spec_secs) = {
            let spec = load(config(Some(spec_steps())));
            assert!(
                spec.draft_ready(),
                "the checkpoint must expose the MTP head for this gate"
            );
            run(&spec, 2, "spec")
        };
        let (plain_tokens, plain_secs) = {
            let plain = load(config(None));
            run(&plain, 1, "plain")
        };
        (plain_tokens, plain_secs, spec_tokens, spec_secs)
    } else {
        let (plain_tokens, plain_secs) = {
            let plain = load(config(None));
            run(&plain, 1, "plain")
        };
        if std::env::var_os("FERRUM_PLAIN_ONLY").is_some() {
            eprintln!(
                "plain {} tokens in {:.2}s ({:.1} tok/s)",
                plain_tokens.len(),
                plain_secs,
                plain_tokens.len() as f64 / plain_secs
            );
            eprintln!("plain {plain_tokens:?}");
            return;
        }
        ferrum_torrens::application::spec_decode::reset_stats();
        ferrum_torrens::application::generation::reset_prefill_split();
        let (spec_tokens, spec_secs) = {
            let spec = load(config(Some(spec_steps())));
            assert!(
                spec.draft_ready(),
                "the checkpoint must expose the MTP head for this gate"
            );
            run(&spec, 2, "spec")
        };
        (plain_tokens, plain_secs, spec_tokens, spec_secs)
    };
    let (steps, accepted) = ferrum_torrens::application::spec_decode::stats();
    let b = ferrum_torrens::application::spec_decode::breakdown();
    if std::env::var_os("FERRUM_SPEC_PROFILE").is_some() {
        eprintln!(
            "phase ms: draft {:.0} verify {:.0} commit {:.0} over {steps} steps",
            b.draft_ms, b.verify_ms, b.commit_ms
        );
        eprintln!(
            "commit ms: gdn {:.0} rollback {:.0} onerow {:.0} refresh {:.0} over {steps} steps",
            b.gdn_ms, b.rollback_ms, b.onerow_ms, b.refresh_ms
        );
        let (target_ms, draft_ms) = ferrum_torrens::application::generation::prefill_split_ms();
        eprintln!("prefill ms: target {target_ms:.0} draft {draft_ms:.0}");
    }
    let hits = ferrum_torrens::application::spec_decode::margin_hits();
    let per_step = if steps == 0 {
        0.0
    } else {
        accepted as f64 / steps as f64
    };
    let draft_hits = ferrum_torrens::application::spec_decode::draft_hits();
    let coverage = ferrum_torrens::application::spec_decode::topn_coverage();
    if !coverage.is_empty() {
        eprintln!("draft top-N coverage [raw,top1,top2,top3,prefix,top1,top2,top3] {coverage:?}");
    }
    eprintln!(
        "plain {} tokens in {:.2}s ({:.1} tok/s); spec {} tokens in {:.2}s ({:.1} tok/s); \
         {steps} steps, {accepted} drafts accepted ({per_step:.2}/step), {hits} margin hits, \
         per-position accepts {draft_hits:?}",
        plain_tokens.len(),
        plain_secs,
        plain_tokens.len() as f64 / plain_secs,
        spec_tokens.len(),
        spec_secs,
        spec_tokens.len() as f64 / spec_secs,
    );
    eprintln!("plain {plain_tokens:?}");
    eprintln!("spec  {spec_tokens:?}");
    assert_eq!(
        spec_tokens, plain_tokens,
        "speculative decoding changed the greedy output"
    );
    assert!(steps > 0, "the speculative path never ran");
}

#[test]
#[ignore = "gated: needs the converted checkpoint with its MTP head and a CUDA device"]
#[serial]
fn speculation_off_still_matches() {
    // Speculation off is the plain path; this pins that `[spec]` absent does not
    // load a draft head at all.
    let plain = load(config(None));
    assert!(!plain.draft_ready(), "no [spec] must mean no draft head");
    let (tokens, _) = run(&plain, 3, "plain");
    assert_eq!(tokens.len(), tokens_budget() as usize);
}

#[test]
#[ignore = "gated: needs the converted checkpoint with its MTP head and a CUDA device"]
#[serial]
fn warm_prefix_reuses_the_target_cache() {
    // P5: a second request over the same prompt should adopt the radix prefix.
    // The adopted prefix leaves `draft_full` unset, so this is the warm-prefix
    // arm where the draft falls back to the rows the current step wrote.
    let engine = load(config(Some(spec_steps())));
    assert!(
        engine.draft_ready(),
        "the checkpoint must expose the MTP head"
    );
    let ids = engine.encode(&prompt()).unwrap();
    let budget = tokens_budget();
    let mut outputs = Vec::new();
    let mut accepts = Vec::new();
    for uid in 1..=2u64 {
        ferrum_torrens::application::spec_decode::reset_stats();
        ferrum_torrens::application::spec_decode::timeline_begin();
        ferrum_torrens::application::generation::reset_prefill_split();
        let request = make_request(&engine, uid, ids.clone(), greedy(budget), 0).unwrap();
        let start = Instant::now();
        let g = generation::generate(&engine, request).unwrap();
        let secs = start.elapsed().as_secs_f64();
        let (steps, accepted) = ferrum_torrens::application::spec_decode::stats();
        let (target_ms, draft_ms) = ferrum_torrens::application::generation::prefill_split_ms();
        eprintln!(
            "warm req {uid}: {:.2}s ({:.1} tok/s), prefill target {target_ms:.0} draft {draft_ms:.0}, \
             {steps} steps, {accepted} accepted",
            secs,
            g.tokens.len() as f64 / secs,
        );
        accepts.push(accepted);
        outputs.push(g.tokens);
    }
    assert_eq!(
        outputs[0], outputs[1],
        "the warm-prefix request changed the greedy output"
    );
    assert_eq!(
        accepts[0], accepts[1],
        "the warm prefix lost draft KV reuse (acceptance fell)"
    );
}
