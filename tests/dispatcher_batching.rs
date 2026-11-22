// Gated measurement for server-side batching (TODO.md item 11). Submits K
// requests at once through the dispatcher and compares the aggregate decode
// throughput with running the same K one at a time. Needs the checkpoint and a
// CUDA device:
//   cargo test --release --features cudarc --test dispatcher_batching -- --ignored --nocapture

#![cfg(feature = "cudarc")]

use std::sync::Arc;
use std::time::Instant;

use serial_test::serial;

use ferrum_torrens::application::dispatcher::{Dispatcher, Job};
use ferrum_torrens::application::engine::load_engine;
use ferrum_torrens::application::generation::{self, make_request};
use ferrum_torrens::config::Config;
use ferrum_torrens::domain::sampling::SamplingParams;

const FTW_DIR: &str = ".model-cache/Qwen3.6-35B-A3B-NVFP4.ftw";

/// Requests per arm. `FERRUM_BATCH_K` sweeps it; the default is the serving K
/// chosen from the decision-177 sweep.
fn batch() -> usize {
    env_usize("FERRUM_BATCH_K", 16)
}

/// Decode tokens per request.
fn tokens() -> u32 {
    env_usize("FERRUM_BATCH_TOKENS", 24) as u32
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn config() -> Config {
    let k = batch();
    // `FERRUM_BATCH_GRAPH=1` captures the decode step at this batch size; the
    // harness defaults to eager so the arms differ only in admission.
    let graph = std::env::var("FERRUM_BATCH_GRAPH").as_deref() == Ok("1");
    format!(
        "[model]\npath = \"{FTW_DIR}\"\ndevice = \"cuda\"\nmax_seq_len = 2048\n\
         max_output_tokens = 64\nmax_prefill_length = 1024\n\
         max_running_requests = {k}\ncuda_graph = {graph}\n\n\
         [kv]\nnum_tokens = 2048\ndtype = \"bf16\"\n\n\
         [moe]\ncache_size_slots = \"auto\"\nprefill_overlap = true\n\n\
         [kernel]\ntriton = true\n"
    )
    .parse()
    .unwrap()
}

fn greedy(max_tokens: u32) -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ignore_eos: true,
        max_tokens,
        ..SamplingParams::default()
    }
}

#[test]
#[ignore = "requires the converted checkpoint and a cuda device"]
#[serial]
fn batching_raises_aggregate_decode_throughput() {
    let engine = Arc::new(load_engine(&config()).unwrap());
    let prompt = engine.encode("The capital of France is").unwrap();

    // Serial: one request at a time, each its own forward (batch 1).
    let mut serial_tokens = 0usize;
    let serial = Instant::now();
    for i in 0..batch() as u64 {
        let request = make_request(&engine, 100 + i, prompt.clone(), greedy(tokens()), i).unwrap();
        let g = generation::generate(&engine, request).unwrap();
        serial_tokens += g.tokens.len();
    }
    let serial_elapsed = serial.elapsed();

    // Batched: all K queued on the dispatcher at once; the worker admits them
    // into one scheduler batch and decodes them on one captured step per token.
    let dispatcher = Dispatcher::new(engine.clone());
    let mut receivers = Vec::with_capacity(batch());
    let batched = Instant::now();
    for i in 0..batch() as u64 {
        let request = make_request(&engine, 200 + i, prompt.clone(), greedy(tokens()), i).unwrap();
        let (reply, rx) = tokio::sync::oneshot::channel();
        assert!(
            dispatcher
                .submit(Job {
                    request,
                    sink: None,
                    reply
                })
                .is_ok()
        );
        receivers.push(rx);
    }
    let mut batched_tokens = 0usize;
    let mut checksum = 0u64;
    for rx in receivers {
        let g = rx.blocking_recv().unwrap().unwrap();
        batched_tokens += g.tokens.len();
        for t in &g.tokens {
            checksum = checksum.wrapping_mul(1099511628211).wrapping_add(*t as u64);
        }
    }
    let batched_elapsed = batched.elapsed();
    drop(dispatcher);

    let serial_tps = serial_tokens as f64 / serial_elapsed.as_secs_f64();
    let batched_tps = batched_tokens as f64 / batched_elapsed.as_secs_f64();
    eprintln!(
        "K={} tokens={}: serial:  {serial_tokens} tok in {:.2}s = {serial_tps:.1} tok/s",
        batch(),
        tokens(),
        serial_elapsed.as_secs_f64()
    );
    eprintln!(
        "batched: {batched_tokens} tok in {:.2}s = {batched_tps:.1} tok/s  ({:.2}x), \
         token checksum {checksum:x}",
        batched_elapsed.as_secs_f64(),
        batched_tps / serial_tps
    );

    assert_eq!(serial_tokens, batch() * tokens() as usize);
    assert_eq!(batched_tokens, batch() * tokens() as usize);
    assert!(
        batched_tps > serial_tps,
        "batching must not reduce aggregate decode throughput"
    );
}

/// Run `k` requests through one dispatcher batch and return their token ids in
/// submission order. The engine is loaded inside the helper so each arm drops
/// its ~17 GiB of pinned expert banks before the next one loads.
fn batched_tokens(k: usize, graph: bool, tokens: u32) -> Vec<Vec<u32>> {
    let mut cfg = config();
    cfg.model.max_running_requests = k;
    cfg.model.cuda_graph = graph;
    let engine = Arc::new(load_engine(&cfg).expect("load the batched engine"));
    let prompt = engine
        .encode("The capital of France is")
        .expect("encode the prompt");
    if graph {
        let captured = engine
            .captured()
            .expect("cuda_graph = true must build the decode graphs");
        assert!(
            captured.max_batch() >= k,
            "the captured set must include the serving batch: {} < {k}",
            captured.max_batch()
        );
    }

    let dispatcher = Dispatcher::new(engine.clone());
    let mut receivers = Vec::with_capacity(k);
    for i in 0..k as u64 {
        let request = make_request(&engine, 100 + i, prompt.clone(), greedy(tokens), i)
            .expect("make request");
        let (reply, rx) = tokio::sync::oneshot::channel();
        assert!(
            dispatcher
                .submit(Job {
                    request,
                    sink: None,
                    reply,
                })
                .is_ok()
        );
        receivers.push(rx);
    }
    let out = receivers
        .into_iter()
        .map(|rx| {
            let g = rx
                .blocking_recv()
                .expect("dispatcher reply")
                .expect("generate");
            assert_eq!(g.tokens.len(), tokens as usize);
            g.tokens
        })
        .collect();
    drop(dispatcher);
    out
}

/// Decision 177's K sweep counted tokens but never compared their values, and
/// the bs=1 capture oracles do not cover a K>1 replay. This pins the numerical
/// contract for the new serving K: a captured batched step must emit exactly
/// what the eager batched step emits, token for token and request for request.
#[test]
#[ignore = "requires the converted checkpoint and a cuda device"]
#[serial]
fn batched_captured_decode_matches_eager_tokens() {
    let k = batch();
    assert!(k > 1, "a batched replay needs more than one request");
    let eager = batched_tokens(k, false, 16);
    let captured = batched_tokens(k, true, 16);
    assert_eq!(captured, eager, "a captured K-way step changed the tokens");
}

/// The config defaults are a serving decision, not just a parser value: K=16
/// with a 16k-token KV pool must fit beside the tower, the expert cache and
/// the capture graphs on the 8 GiB target. This loads the defaults unchanged
/// and runs one short K-way batch through the dispatcher.
#[test]
#[ignore = "requires the converted checkpoint and a cuda device"]
#[serial]
fn serving_defaults_load_and_batch_on_the_device() {
    let cfg: Config = format!(
        "[model]\npath = \"{FTW_DIR}\"\ndevice = \"cuda\"\ncuda_graph = true\n\n\
         [moe]\ncache_size_slots = \"auto\"\nprefill_overlap = true\n\n\
         [kernel]\ntriton = true\n"
    )
    .parse()
    .unwrap();
    assert_eq!(cfg.model.max_running_requests, 16);
    assert_eq!(cfg.kv_tokens(), 16384);

    let engine = Arc::new(load_engine(&cfg).expect("load the default-serving engine"));
    assert_eq!(engine.limits().max_running_requests, 16);
    let captured = engine
        .captured()
        .expect("the default config must keep its decode graphs");
    assert_eq!(captured.max_batch(), 16);

    let prompt = engine
        .encode("The capital of France is")
        .expect("encode the prompt");
    let dispatcher = Dispatcher::new(engine.clone());
    let mut receivers = Vec::with_capacity(16);
    for i in 0..16u64 {
        let request = make_request(&engine, 300 + i, prompt.clone(), greedy(4), i).unwrap();
        let (reply, rx) = tokio::sync::oneshot::channel();
        assert!(
            dispatcher
                .submit(Job {
                    request,
                    sink: None,
                    reply,
                })
                .is_ok()
        );
        receivers.push(rx);
    }
    for rx in receivers {
        let g = rx.blocking_recv().unwrap().unwrap();
        assert_eq!(g.tokens.len(), 4);
    }
    drop(dispatcher);
}
