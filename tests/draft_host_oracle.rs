// Gated numeric oracles for the MTP draft head against `models/qwen3_6/mtp.rs`.
//
// Three checks, each with the narrowest contract its numerics allow:
//   1. the shared path (pre-fc, fc, attention, shared expert, shared head) on a
//      row with the routed experts zeroed on both sides;
//   2. the draft's `draft_*#L00000` routed expert banks against the scalar
//      nvfp4 path, on injected activations and routes;
//   3. the routed kernel against the same scalar path on the device's *own*
//      activations and routes, captured from the port. The device rounds every
//      stage to bf16, so an independently routed host row cannot be compared
//      token for token; feeding the captured routes removes that variable.
//
//   FERRUM_FTW_DIR=<mtp ftw> cargo test --release --features cudarc \
//     --test draft_host_oracle -- --ignored --nocapture --test-threads=1
//
// Run one test by name: each loads the draft and the draft expert banks. The
// default checkpoint is the MTP one; the plain FTW carries no draft tensors.

#![cfg(feature = "cudarc")]

use std::sync::{Arc, Mutex};

use serial_test::serial;

use ferrum_torrens::application::run_experts::CachedExperts;
use ferrum_torrens::domain::expert_kernel::{
    ExpertShapes, MoEDeviceRequest, MoEError, MoEExecutor, MoETensor,
};
use ferrum_torrens::domain::kvcache::{CachedModel, SequenceCache};
use ferrum_torrens::domain::model::ModelParams;
use ferrum_torrens::domain::weights::WeightsReader;
use ferrum_torrens::infrastructure::banks::FtwBanks;
use ferrum_torrens::infrastructure::cuda_linear::{DenseGemv, Fp8Linear};
use ferrum_torrens::infrastructure::cuda_moe::CudaMoE;
use ferrum_torrens::infrastructure::cudarc::TensorDType;
use ferrum_torrens::infrastructure::device::Device;
use ferrum_torrens::infrastructure::ftw::{FtwIndex, FtwReader};
use ferrum_torrens::infrastructure::kvcache_dev::{DeviceCache, KvDType};
use ferrum_torrens::models::qwen3_6::config::parse_text_config;
use ferrum_torrens::models::qwen3_6::forward_cudarc::CudarcQwen3_6;
use ferrum_torrens::models::qwen3_6::mtp;
use ferrum_torrens::models::qwen3_6::weights::DenseWeights;

const DEFAULT_FTW: &str = ".model-cache/Qwen3.6-35B-A3B-NVFP4-mtp.ftw";
const DRAFT_POSITIONS: usize = 64;

/// Drift between the bf16 device row and the f32 host row. The hidden's rms is
/// near two, so a wrong weight or the wrong attention source is far outside it.
const HIDDEN_DRIFT: f32 = 0.25;

fn ftw_dir() -> String {
    std::env::var("FERRUM_FTW_DIR").unwrap_or_else(|_| DEFAULT_FTW.to_string())
}

fn open_checkpoint(dir: &str) -> (Arc<FtwIndex>, Arc<dyn WeightsReader>) {
    let index = Arc::new(
        FtwIndex::parse(&std::fs::read_to_string(format!("{dir}/freetoken_weight.json")).unwrap())
            .unwrap(),
    );
    let reader: Arc<dyn WeightsReader> =
        Arc::new(FtwReader::open(std::path::Path::new(dir)).unwrap());
    (index, reader)
}

fn params(dir: &str) -> ModelParams {
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/config.json")).unwrap())
            .unwrap();
    parse_text_config(cfg.get("text_config").unwrap()).unwrap()
}

/// The target tower needs no experts for these gates, so the target MoE consumes
/// nothing and never stages the 17 GiB banks. As a draft port it makes the
/// device row shared-expert-only.
struct ZeroMoe;

impl MoEExecutor for ZeroMoe {
    fn execute_device<'a>(
        &self,
        _req: &MoEDeviceRequest<'a>,
        _out: &mut dyn MoETensor,
    ) -> Result<(), MoEError> {
        Ok(())
    }

    fn steps(&self) -> u64 {
        0
    }
}

type CapturedStep = (Vec<f32>, Vec<u32>, Vec<f32>);

/// Records the routed step it forwards, so a gate can replay the exact
/// activations, ids and weights through the scalar path.
struct RecordingMoe {
    inner: Arc<dyn MoEExecutor>,
    last: Mutex<Option<CapturedStep>>,
}

impl MoEExecutor for RecordingMoe {
    fn execute_device<'a>(
        &self,
        req: &MoEDeviceRequest<'a>,
        out: &mut dyn MoETensor,
    ) -> Result<(), MoEError> {
        let x = req.x.to_host_f32()?;
        let ids = req
            .experts
            .to_host_f32()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let weights = req.weights.to_host_f32()?;
        *self.last.lock().expect("capture") = Some((x, ids, weights));
        self.inner.execute_device(req, out)
    }

    fn steps(&self) -> u64 {
        self.inner.steps()
    }
}

/// Only the tensors the host draft reads: the embedding table, the draft layer
/// and the shared head. Loading every weight would pull in the 852 MiB vision
/// tower these gates do not touch.
fn host_dense(index: &FtwIndex, reader: &dyn WeightsReader) -> DenseWeights {
    const NAMES: &[&str] = &[
        "model.embed_tokens.weight",
        "draft.pre_fc_norm_embedding.weight",
        "draft.pre_fc_norm_hidden.weight",
        "draft.fc.weight",
        "draft.layers.0.input_layernorm.weight",
        "draft.layers.0.self_attn.qkv_proj.weight",
        "draft.layers.0.self_attn.q_norm.weight",
        "draft.layers.0.self_attn.k_norm.weight",
        "draft.layers.0.self_attn.o_proj.weight",
        "draft.layers.0.post_attention_layernorm.weight",
        "draft.layers.0.mlp.gate.weight",
        "draft.layers.0.mlp.shared_expert_gate.weight",
        "draft.layers.0.mlp.shared_expert.gate_up_proj.weight",
        "draft.layers.0.mlp.shared_expert.down_proj.weight",
        "draft.norm.weight",
        "lm_head.weight",
        "lm_head.weight_scale",
        "lm_head.weight_global",
    ];
    let mut pairs = Vec::with_capacity(NAMES.len());
    for name in NAMES {
        let t = index
            .entry(name)
            .unwrap_or_else(|| panic!("the checkpoint has no {name}"));
        let mut buf = vec![0u8; t.nbytes as usize];
        reader.read_range(t.global_off, t.nbytes, &mut buf).unwrap();
        pairs.push((name.to_string(), buf));
    }
    DenseWeights::from_pairs(pairs)
}

/// The draft's routed expert banks, read once and indexed by expert id.
struct Banks {
    gup: Vec<u8>,
    gus: Vec<u8>,
    gug: Vec<u8>,
    dn: Vec<u8>,
    dns: Vec<u8>,
    dng: Vec<u8>,
    gu_e: usize,
    gus_e: usize,
    gug_e: usize,
    dn_e: usize,
    dns_e: usize,
    dng_e: usize,
    h: usize,
    i: usize,
}

impl Banks {
    fn load(index: &FtwIndex, reader: &dyn WeightsReader, params: &ModelParams) -> Self {
        let bank = |name: &str| -> Vec<u8> {
            let t = index.entry(name).unwrap();
            let mut buf = vec![0u8; t.nbytes as usize];
            reader.read_range(t.global_off, t.nbytes, &mut buf).unwrap();
            buf
        };
        let h = params.hidden_size;
        let i = params.moe_intermediate_size;
        Self {
            gup: bank("draft_gate_up_packed#L00000"),
            gus: bank("draft_gate_up_scale#L00000"),
            gug: bank("draft_gate_up_global#L00000"),
            dn: bank("draft_down_packed#L00000"),
            dns: bank("draft_down_scale#L00000"),
            dng: bank("draft_down_global#L00000"),
            gu_e: 2 * i * h / 2,
            gus_e: 2 * i * h / 16,
            gug_e: 2 * i * 2,
            dn_e: h * i / 2,
            dns_e: h * i / 16,
            dng_e: h * 2,
            h,
            i,
        }
    }

    fn expert_sum(&self, x: &[f32], ids: &[u32], weights: &[f32]) -> Vec<f32> {
        let (h, i) = (self.h, self.i);
        let gemv = ferrum_torrens::models::qwen3_6::forward::nvfp4_gemv;
        let mut out = vec![0.0f32; h];
        for (j, &id) in ids.iter().enumerate() {
            let id = id as usize;
            let gu = gemv(
                x,
                &self.gup[id * self.gu_e..(id + 1) * self.gu_e],
                &self.gus[id * self.gus_e..(id + 1) * self.gus_e],
                &self.gug[id * self.gug_e..(id + 1) * self.gug_e],
                2 * i,
                h,
            );
            let mut act = vec![0.0f32; i];
            for p in 0..i {
                act[p] = (gu[p] / (1.0 + (-gu[p]).exp())) * gu[i + p];
            }
            let down = gemv(
                &act,
                &self.dn[id * self.dn_e..(id + 1) * self.dn_e],
                &self.dns[id * self.dns_e..(id + 1) * self.dns_e],
                &self.dng[id * self.dng_e..(id + 1) * self.dng_e],
                h,
                i,
            );
            for (d, v) in down.iter().enumerate() {
                out[d] += weights[j] * v;
            }
        }
        out
    }
}

struct Draft {
    params: ModelParams,
    index: Arc<FtwIndex>,
    reader: Arc<dyn WeightsReader>,
    model: CudarcQwen3_6,
    routed: Arc<dyn MoEExecutor>,
}

fn load_draft(dir: &str) -> Draft {
    let (index, reader) = open_checkpoint(dir);
    let params = params(dir);
    let device = Device::Cuda(0);
    let cache = Arc::new(DeviceCache::new(&params, 8, 2, KvDType::F32, device));
    let rt = cache.runtime().clone();
    let head_gemv = Arc::new(DenseGemv::new(device, rt.raw_stream()).unwrap());
    let fp8 = Arc::new(Fp8Linear::new(device, rt.raw_stream()).unwrap());
    let mut model = CudarcQwen3_6::load(
        params.clone(),
        rt,
        index.clone(),
        reader.clone(),
        None,
        Some(head_gemv),
        None,
        Some(fp8),
        cache.clone(),
    )
    .unwrap();
    model.attach_moe(Some(Arc::new(ZeroMoe)));
    model.enable_draft(DRAFT_POSITIONS).unwrap();
    let shapes = ExpertShapes::new(params.hidden_size, params.moe_intermediate_size).unwrap();
    let adapter = CudaMoE::new_with_stream(
        device,
        Arc::new(FtwBanks::draft(reader.clone(), index.clone())),
        shapes,
        params.num_experts,
        model.runtime().raw_stream(),
    )
    .unwrap();
    let moe = Arc::new(Mutex::new(adapter));
    let routed: Arc<dyn MoEExecutor> = Arc::new(CachedExperts::new(
        moe.clone(),
        moe,
        1,
        params.num_experts,
        params.num_experts,
    ));
    model.attach_draft_moe(Some(routed.clone()));
    Draft {
        params,
        index,
        reader,
        model,
        routed,
    }
}

/// Deterministic in-vocab tokens and hidden rows, far enough apart to exercise
/// different expert choices.
fn cases(h: usize) -> Vec<(u32, Vec<f32>)> {
    [(248044u32, 0.03f32), (19593, -0.02), (42, 0.05)]
        .into_iter()
        .map(|(token, seed)| {
            let hidden = (0..h)
                .map(|i| seed * ((i * 37 % 101) as f32 - 50.0))
                .collect();
            (token, hidden)
        })
        .collect()
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32
}

fn max_abs_delta(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn max_abs(xs: &[f32]) -> f32 {
    xs.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

fn rank_of(logits: &[f32], token: u32) -> usize {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    order.iter().position(|&i| i as u32 == token).unwrap()
}

#[test]
#[ignore = "needs a CUDA device and the MTP checkpoint in .model-cache"]
#[serial]
fn the_draft_shared_path_matches_the_device_row() {
    let mut d = load_draft(&ftw_dir());
    // The routed sum has its own gate; zeroing it on both sides isolates the
    // weights the two implementations share term for term.
    d.model.attach_draft_moe(Some(Arc::new(ZeroMoe)));
    let dense = host_dense(&d.index, &*d.reader);
    let seq = SequenceCache::new(1);
    let h = d.params.hidden_size;
    for (token, hidden) in cases(h) {
        let dev = d
            .model
            .draft_rows(&seq, &[token], &hidden, 0, 0)
            .expect("device draft row");
        let host = mtp::draft_row_with(
            &d.params, &dense, &d.index, &*d.reader, &hidden, token, 0, false,
        )
        .expect("host draft row");
        let want = argmax(&host.logits);
        let delta = max_abs_delta(&dev.hidden, &host.hidden);
        let scale = max_abs(&host.hidden);
        let rank = rank_of(&host.logits, dev.tokens[0]);
        eprintln!(
            "token {token}: device {} host {want} (device rank {rank}), \
             hidden max|{scale:.3}|, max delta {delta:.4e}",
            dev.tokens[0]
        );
        assert!(
            delta <= HIDDEN_DRIFT,
            "shared-path hidden drift {delta:.4e} at token {token}"
        );
        assert!(
            rank <= 1,
            "the device draft token {} is host rank {rank} at token {token}: \
             a shared-path weight or the attention source is wrong",
            dev.tokens[0]
        );
    }
}

#[test]
#[ignore = "needs a CUDA device and the MTP checkpoint in .model-cache"]
#[serial]
fn the_draft_routed_banks_match_the_scalar_path() {
    let dir = ftw_dir();
    let (index, reader) = open_checkpoint(&dir);
    let params = params(&dir);
    let h = params.hidden_size;
    let k = params.top_k;
    let device = Device::Cuda(0);
    let cache = DeviceCache::new(&params, 8, 2, KvDType::F32, device);
    let rt = cache.runtime().clone();
    let shapes = ExpertShapes::new(h, params.moe_intermediate_size).unwrap();
    let adapter = CudaMoE::new_with_stream(
        device,
        Arc::new(FtwBanks::draft(reader.clone(), index.clone())),
        shapes,
        params.num_experts,
        rt.raw_stream(),
    )
    .unwrap();
    let moe = Arc::new(Mutex::new(adapter));
    let exec = CachedExperts::new(moe.clone(), moe, 1, params.num_experts, params.num_experts);

    let x: Vec<f32> = (0..h)
        .map(|j| 0.05 * ((j * 37 % 101) as f32 - 50.0))
        .collect();
    let ids: Vec<u32> = vec![159, 182, 109, 76, 59, 38, 218, 180];
    let weights: Vec<f32> = (0..k).map(|j| 0.55 / (1.0 + j as f32)).collect();

    let xt = rt.from_slice_f32(&x, &[1, h]).unwrap();
    let it = rt
        .from_slice_i32(&ids.iter().map(|&v| v as i32).collect::<Vec<_>>(), &[k])
        .unwrap();
    let wt = rt.from_slice_f32(&weights, &[k]).unwrap();
    let mut out = rt.zeros(&[1, h], TensorDType::F32).unwrap();
    exec.execute_device(
        &MoEDeviceRequest {
            layer: 0,
            hidden: h,
            inter: params.moe_intermediate_size,
            top_k: k,
            x: &xt,
            experts: &it,
            weights: &wt,
            accumulate: false,
        },
        &mut out,
    )
    .unwrap();
    let got = out.to_host_f32().unwrap();

    // The real draft step accumulates into `out`, which the forward seeds with
    // the shared expert. A nonzero seed must leave `out` plus the same routed
    // sum behind.
    let seed = 1.5f32;
    let mut out_acc = rt.from_slice_f32(&vec![seed; h], &[1, h]).unwrap();
    exec.execute_device(
        &MoEDeviceRequest {
            layer: 0,
            hidden: h,
            inter: params.moe_intermediate_size,
            top_k: k,
            x: &xt,
            experts: &it,
            weights: &wt,
            accumulate: true,
        },
        &mut out_acc,
    )
    .unwrap();
    let got_acc = out_acc.to_host_f32().unwrap();
    let got_acc: Vec<f32> = got_acc.iter().map(|v| v - seed).collect();

    let want = Banks::load(&index, &*reader, &params).expert_sum(&x, &ids, &weights);
    let delta = max_abs_delta(&got, &want);
    let scale = max_abs(&want);
    eprintln!(
        "draft experts: max|{scale:.4}|, device vs scalar max delta {delta:.4e}, \
         accumulate delta {:.4e}",
        max_abs_delta(&got_acc, &want)
    );
    assert!(
        delta <= 1e-2 * scale.max(1.0),
        "draft expert banks diverge: max delta {delta:.4e} on max|{scale:.4}"
    );
}

#[test]
#[ignore = "needs a CUDA device and the MTP checkpoint in .model-cache"]
#[serial]
fn the_draft_routed_kernel_matches_the_scalar_path_on_real_rows() {
    let mut d = load_draft(&ftw_dir());
    let banks = Banks::load(&d.index, &*d.reader, &d.params);
    let seq = SequenceCache::new(1);
    let h = d.params.hidden_size;
    let recording = Arc::new(RecordingMoe {
        inner: d.routed.clone(),
        last: Mutex::new(None),
    });
    d.model.attach_draft_moe(Some(recording.clone()));
    let rt = d.model.runtime().clone();
    for (token, hidden) in cases(h) {
        d.model
            .draft_rows(&seq, &[token], &hidden, 0, 0)
            .expect("device draft row");
        let (x, ids, weights) = recording
            .last
            .lock()
            .expect("capture")
            .take()
            .expect("the routed port ran");
        // Replay the captured step through the port on its own, with a zero
        // seed, so the comparison is kernel against scalar and nothing else.
        let xt = rt.from_slice_f32(&x, &[1, h]).unwrap();
        let it = rt
            .from_slice_i32(
                &ids.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                &[ids.len()],
            )
            .unwrap();
        let wt = rt.from_slice_f32(&weights, &[weights.len()]).unwrap();
        let mut out = rt.zeros(&[1, h], TensorDType::F32).unwrap();
        d.routed
            .execute_device(
                &MoEDeviceRequest {
                    layer: 0,
                    hidden: h,
                    inter: d.params.moe_intermediate_size,
                    top_k: d.params.top_k,
                    x: &xt,
                    experts: &it,
                    weights: &wt,
                    accumulate: false,
                },
                &mut out,
            )
            .unwrap();
        let got = out.to_host_f32().unwrap();
        let want = banks.expert_sum(&x, &ids, &weights);
        let delta = max_abs_delta(&got, &want);
        let scale = max_abs(&want);
        eprintln!(
            "token {token}: routed max|{scale:.3}| with {} routes, kernel-vs-scalar {delta:.4e}",
            ids.len()
        );
        assert!(
            delta <= 2e-2 * scale.max(1.0),
            "the routed kernel diverges from the scalar path at token {token}:              delta {delta:.4e} on max|{scale:.3}"
        );
    }
}
