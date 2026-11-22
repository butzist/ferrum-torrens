//! The Qwen3.6 vision tower on the cudarc runtime.
//!
//! Same math as the host f32 forward in `vision.rs`, but the transformer
//! blocks and the merger run on the device: the dense projections are f32
//! cuBLAS GEMMs (f32, not bf16: the block LNs amplify an activation-noise
//! floor exponentially across depth, so the tower needs the low noise),
//! softmax are compositions of the committed elementwise, reduce and
//! batched-GEMM kernels, and no new cubin is needed. Image preprocessing
//! (decode, resize, normalize, patchify) stays on the host -- an encode is
//! one small host pass plus one device kernel stream, not a Gflop-scale CPU
//! sweep. Weights upload widened from the checkpoint's bf16.
//!
//! Parity with the host forward is a gated test (`tests/vision_cudarc_tower.rs`)
//! and the engine-level gate stays `tests/vision_smoke.rs`.
//!
//! The device run is exactly the host forward's op graph: f32 GEMMs for the
//! dense projections with f32 column biases (`add_col`), f32
//! LayerNorms built from row sums and scale-shift ops, full (non-causal)
//! attention as two f32 `bmm`s around `softmax_last`, a f32 GELU composed
//! from scalar/unary ops, and a f32 row gather for the merge groups.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::Value;

use crate::infrastructure::cudarc::{Runtime, Tensor};
use crate::models::qwen3_6::config::parse_vision_config;
use crate::models::qwen3_6::{image_prep, vision};

type R<T> = Result<T, String>;

const EPS: f32 = 1e-6;
// 2 * sqrt(2 / pi): the tanh-gelu argument scale.
const GELU_K: f32 = 1.595_769;
// The tanh-gelu cubic coefficient.
const GELU_C2: f32 = 0.044_715;

fn io<T>(r: Result<T, crate::domain::expert_kernel::MoEError>) -> R<T> {
    r.map_err(|e| e.to_string())
}

fn upload_f32(rt: &Runtime, vals: &[f32], shape: &[usize]) -> R<Tensor> {
    rt.from_slice_f32(vals, shape).map_err(|e| e.to_string())
}

fn upload_i32(rt: &Runtime, vals: &[i32]) -> R<Tensor> {
    let shape = [vals.len()];
    rt.from_slice_i32(vals, &shape).map_err(|e| e.to_string())
}

// Tensor-op wrappers, each turning a runtime error into the port's string
// error so the forward can chain on plain `?`.
fn tmatf(a: &Tensor, w: &Tensor) -> R<Tensor> {
    io(a.matmul_nt_f32(w))
}

fn tadd(a: &Tensor, b: &Tensor) -> R<Tensor> {
    io(a.add(b))
}

fn tmul(a: &Tensor, b: &Tensor) -> R<Tensor> {
    io(a.mul(b))
}

fn tsc(a: &Tensor, s: f32) -> R<Tensor> {
    io(a.mul_scalar(s))
}

fn tasc(a: &Tensor, s: f32) -> R<Tensor> {
    io(a.add_scalar(s))
}

fn tcol_add(a: &Tensor, b: &Tensor) -> R<Tensor> {
    io(a.add_col(b))
}

fn tcol_mul(a: &Tensor, s: &Tensor) -> R<Tensor> {
    io(a.col_mul(s))
}

fn trow_mul(a: &Tensor, s: &Tensor) -> R<Tensor> {
    io(a.row_mul(s))
}

fn tsoft(a: &Tensor) -> R<Tensor> {
    io(a.softmax_last())
}

fn tbmm(a: &Tensor, b: &Tensor) -> R<Tensor> {
    io(a.bmm(b))
}

fn tsum(a: &Tensor) -> R<Tensor> {
    io(a.sum_last())
}

fn trecip(a: &Tensor) -> R<Tensor> {
    io(a.reciprocal())
}

fn tsqrt(a: &Tensor) -> R<Tensor> {
    io(a.sqrt())
}

fn tcont(a: &Tensor) -> R<Tensor> {
    io(a.contiguous())
}

fn tperm(a: &Tensor, dims: &[usize]) -> R<Tensor> {
    io(a.permute(dims))
}

fn tresh(a: &Tensor, s: &[usize]) -> R<Tensor> {
    io(a.reshape(s))
}

fn tnarrow(a: &Tensor, dim: usize, start: usize, len: usize) -> R<Tensor> {
    io(a.narrow(dim, start, len))
}

fn tview(a: &Tensor, s: &[usize]) -> R<Tensor> {
    io(a.view(s))
}

fn tgather(a: &Tensor, idx: &Tensor) -> R<Tensor> {
    io(a.gather_rows(idx))
}

fn thost(a: &Tensor) -> R<Vec<f32>> {
    io(a.to_host_f32())
}

/// A loaded vision tower whose encode runs on the CUDA device.
pub struct Qwen3_6VisionCudarc {
    config: crate::models::qwen3_6::config::VisionConfig,
    rt: Runtime,
    image_token_id: u32,
    dev: DevWeights,
}

struct DevWeights {
    // Host-side widened f32 weights and their optional pinned mirror.
    host: Arc<HostVisionWeights>,
    // A/B knob: `FERRUM_VISION_ASYNC_STAGE=0` keeps the blocking pageable path.
    async_stage: bool,
    // Double-buffered device ring that stages one weight tensor at a time.
    ring: Tensor,
    // Size (in f32 elements) of one ring slot; the ring holds two slots.
    max_tensor: usize,
    slot: std::sync::atomic::AtomicUsize,
    // [hidden, 1] f32 ones: the outer-product operand that broadcasts the
    // LayerNorm mean over the token width.
    ones: Tensor,
    // Number of ViT blocks.
    depth: usize,
    // Base position embedding table, widened to f32, for per-image grid
    // interpolation at encode time.
    pos_embed: Vec<f32>,
}

impl crate::domain::model::VisionTower for Qwen3_6VisionCudarc {
    fn encode(&self, image_bytes: &[u8]) -> R<crate::domain::model::EncodedImage> {
        // Identical host preprocessing to the host tower's entry point.
        let (w, h, px) = image_prep::decode_rgb(image_bytes)?;
        let cfg = &self.config;
        let (nw, nh) =
            vision::Qwen3_6Vision::vision_resize(w, h, cfg.patch_size, cfg.spatial_merge_size, 224);
        let shrunk = image_prep::resize_rgb(&px, w, h, nw, nh);
        let chw = image_prep::to_chw(&shrunk, nw as usize, nh as usize);
        let normed = image_prep::normalize_rgb(&chw, nw as usize, nh as usize);
        let rows = self.encode_pixels(&normed, nh as usize, nw as usize)?;
        let step = cfg.patch_size * cfg.spatial_merge_size;
        let (grid_h, grid_w) = (nh as usize / step, nw as usize / step);
        if rows.len() != grid_h * grid_w {
            return Err(format!(
                "the tower returned {} rows for a {grid_h}x{grid_w} merged grid",
                rows.len()
            ));
        }
        Ok(crate::domain::model::EncodedImage {
            rows,
            grid_h,
            grid_w,
        })
    }

    fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    fn debug_x0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_x0(pixels, h, w).ok()
    }

    fn debug_x1(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_x1(pixels, h, w).ok()
    }

    fn debug_ln0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_ln0(pixels, h, w).ok()
    }

    fn debug_q0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_q0(pixels, h, w).ok()
    }

    fn debug_kv0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_kv0(pixels, h, w).ok()
    }

    fn debug_heads0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_heads0(pixels, h, w).ok()
    }

    fn debug_xf(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_xn(pixels, h, w, self.dev.depth).ok()
    }

    fn debug_xn(&self, pixels: &[f32], h: usize, w: usize, n: usize) -> Option<Vec<f32>> {
        self.probe_xn(pixels, h, w, n).ok()
    }

    fn debug_ctx0(&self, pixels: &[f32], h: usize, w: usize) -> Option<Vec<f32>> {
        self.probe_ctx0(pixels, h, w).ok()
    }
}

impl Qwen3_6VisionCudarc {
    /// Stage one weight tensor into the device ring and return a view over it.
    /// The async path issues a single pinned-source DMA on the device stream;
    /// the A/B path keeps the old blocking pageable copy. The ring is reused,
    /// so only one tensor (plus its double-buffer slot) is device-resident.
    fn stage(&self, name: &str, shape: &[usize]) -> R<Tensor> {
        let expected: usize = shape.iter().product();
        use std::sync::atomic::Ordering;
        let slot = self.dev.slot.load(Ordering::Relaxed);
        let offset_elems = slot * self.dev.max_tensor;
        self.dev
            .slot
            .store(if slot == 0 { 1 } else { 0 }, Ordering::Relaxed);
        let len = if self.dev.async_stage {
            let (source_offset, len) = self
                .dev
                .host
                .offsets
                .get(name)
                .copied()
                .ok_or_else(|| format!("missing {name}"))?;
            if len != expected {
                return Err(format!(
                    "expected {expected} f32 values for {name}, got {len}"
                ));
            }
            let pinned = self
                .dev
                .host
                .pinned
                .as_ref()
                .ok_or_else(|| "async staging without a pinned buffer".to_string())?;
            let src = pinned.ptr + (source_offset * 4) as u64;
            let dst = self.dev.ring.device_ptr() + (offset_elems * 4) as u64;
            // SAFETY: `src` is a live range of the pinned buffer, `dst` is a live
            // slot of the ring, and both copies and GEMMs queue on one stream,
            // so the slot is not reused before the consumer has read it.
            unsafe {
                self.rt
                    .driver()
                    .copy_batch_async(&[dst], &[src], &[len * 4], self.rt.raw_stream())
            }
            .map_err(|e| e.to_string())?;
            len
        } else {
            let vals = self
                .dev
                .host
                .get(name)
                .ok_or_else(|| format!("missing {name}"))?;
            if vals.len() != expected {
                return Err(format!(
                    "expected {expected} f32 values for {name}, got {}",
                    vals.len()
                ));
            }
            self.rt.synchronize().map_err(|e| e.to_string())?;
            let ptr = self.dev.ring.device_ptr() + (offset_elems * 4) as u64;
            let bytes =
                unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            unsafe { self.rt.driver().copy_h2d(ptr, bytes) }.map_err(|e| e.to_string())?;
            vals.len()
        };
        let view = self
            .dev
            .ring
            .narrow(0, offset_elems, len)
            .map_err(|e| e.to_string())?;
        view.reshape(shape).map_err(|e| e.to_string())
    }

    fn probe_x0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        thost(&self.patch_pos(pixels, h, w)?)
    }

    fn probe_x1(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        thost(&self.block(&x, 0, self.config.num_heads)?)
    }

    fn probe_ln0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        let dim = x.shape()[1];
        let ln1_g = self.stage("visual.blocks.0.norm1.weight", &[dim])?;
        let ln1_b = self.stage("visual.blocks.0.norm1.bias", &[dim])?;
        thost(&layer_norm(&x, &ln1_g, &ln1_b, &self.dev.ones)?)
    }

    fn probe_q0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        let dim = x.shape()[1];
        let ln1_g = self.stage("visual.blocks.0.norm1.weight", &[dim])?;
        let ln1_b = self.stage("visual.blocks.0.norm1.bias", &[dim])?;
        let qkv_w = self.stage("visual.blocks.0.attn.qkv.weight", &[3 * dim, dim])?;
        let qkv_b = self.stage("visual.blocks.0.attn.qkv.bias", &[3 * dim])?;
        let a = layer_norm(&x, &ln1_g, &ln1_b, &self.dev.ones)?;
        let q = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, 0, dim))?)?,
            &io(qkv_b.narrow(0, 0, dim))?,
        )?;
        thost(&q)
    }

    fn probe_kv0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        let dim = x.shape()[1];
        let ln1_g = self.stage("visual.blocks.0.norm1.weight", &[dim])?;
        let ln1_b = self.stage("visual.blocks.0.norm1.bias", &[dim])?;
        let qkv_w = self.stage("visual.blocks.0.attn.qkv.weight", &[3 * dim, dim])?;
        let qkv_b = self.stage("visual.blocks.0.attn.qkv.bias", &[3 * dim])?;
        let a = layer_norm(&x, &ln1_g, &ln1_b, &self.dev.ones)?;
        let k = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, dim, dim))?)?,
            &io(qkv_b.narrow(0, dim, dim))?,
        )?;
        let v = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, 2 * dim, dim))?)?,
            &io(qkv_b.narrow(0, 2 * dim, dim))?,
        )?;
        let kh = thost(&k)?;
        let vh = thost(&v)?;
        Ok(kh.into_iter().chain(vh).collect())
    }

    fn probe_heads0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        let dim = x.shape()[1];
        let heads = self.config.num_heads;
        let hd = dim / heads;
        let seq = x.shape()[0];
        let ln1_g = self.stage("visual.blocks.0.norm1.weight", &[dim])?;
        let ln1_b = self.stage("visual.blocks.0.norm1.bias", &[dim])?;
        let qkv_w = self.stage("visual.blocks.0.attn.qkv.weight", &[3 * dim, dim])?;
        let qkv_b = self.stage("visual.blocks.0.attn.qkv.bias", &[3 * dim])?;
        let a = layer_norm(&x, &ln1_g, &ln1_b, &self.dev.ones)?;
        let q = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, 0, dim))?)?,
            &io(qkv_b.narrow(0, 0, dim))?,
        )?;
        let qf = heads3(&q, seq, heads, hd)?;
        thost(&qf)
    }

    /// The state after `n` ViT blocks.
    fn probe_xn(&self, pixels: &[f32], h: usize, w: usize, n: usize) -> R<Vec<f32>> {
        let mut x = self.patch_pos(pixels, h, w)?;
        let heads = self.config.num_heads;
        for li in 0..n {
            x = self.block(&x, li, heads)?;
        }
        thost(&x)
    }

    fn probe_ctx0(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<f32>> {
        let x = self.patch_pos(pixels, h, w)?;
        let heads = self.config.num_heads;
        let dim = x.shape()[1];
        let hd = dim / heads;
        let seq = x.shape()[0];
        let ln1_g = self.stage("visual.blocks.0.norm1.weight", &[dim])?;
        let ln1_b = self.stage("visual.blocks.0.norm1.bias", &[dim])?;
        let qkv_w = self.stage("visual.blocks.0.attn.qkv.weight", &[3 * dim, dim])?;
        let qkv_b = self.stage("visual.blocks.0.attn.qkv.bias", &[3 * dim])?;
        let a = layer_norm(&x, &ln1_g, &ln1_b, &self.dev.ones)?;
        let q = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, 0, dim))?)?,
            &io(qkv_b.narrow(0, 0, dim))?,
        )?;
        let k = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, dim, dim))?)?,
            &io(qkv_b.narrow(0, dim, dim))?,
        )?;
        let v = tcol_add(
            &tmatf(&a, &io(qkv_w.narrow(0, 2 * dim, dim))?)?,
            &io(qkv_b.narrow(0, 2 * dim, dim))?,
        )?;
        let qf = heads3(&q, seq, heads, hd)?;
        let kf = heads3(&k, seq, heads, hd)?;
        let vf = heads3(&v, seq, heads, hd)?;
        let ktr = tcont(&tperm(&kf, &[0, 2, 1])?)?;
        let scale = 1.0 / (hd as f32).sqrt();
        let scores = tbmm(&qf, &ktr)?;
        let scores = tresh(&scores, &[heads * seq, seq])?;
        let probs3 = tresh(&tsoft(&tsc(&scores, scale)?)?, &[heads, seq, seq])?;
        let ctx = tbmm(&probs3, &vf)?;
        let ctx = tresh(&tcont(&tperm(&ctx, &[1, 0, 2])?)?, &[seq, dim])?;
        thost(&ctx)
    }

    /// Host preprocessing plus the device patch-embed and pos embed: the per
    /// patch features as a f32 `[seq, hidden]` token matrix.
    fn patch_pos(&self, pixels: &[f32], h: usize, w: usize) -> R<Tensor> {
        let cfg = &self.config;
        if !cfg.deepstack_visual_indexes.is_empty() {
            return Err("deepstack visual indexes are not supported".into());
        }
        let c = cfg.in_channels;
        let p = cfg.patch_size;
        let hidden = cfg.hidden_size;
        if p == 0 || !h.is_multiple_of(p) || !w.is_multiple_of(p) {
            return Err(format!("image size {h}x{w} must be multiples of {}", p));
        }
        let gh = h / p;
        let gw = w / p;
        let seq = gh * gw;
        if pixels.len() != c * h * w {
            return Err(format!(
                "pixel buffer is {}, expected {} for {h}x{w}",
                pixels.len(),
                c * h * w
            ));
        }
        let kf = cfg.temporal_patch_size;
        let time_dim = c * kf * p * p;

        // Host-side patch layout, then one f32 GEMM for the conv over
        // stretched patches (both time frames carry the same picture).
        let patch_rows: Vec<Vec<f32>> = vision::patchify(pixels, c, h, w, p)
            .iter()
            .map(|patch| vision::stretch_to_time(patch, c, kf, p))
            .collect();
        let stretch: Vec<f32> = patch_rows.iter().flatten().copied().collect();
        let patch_t = upload_f32(&self.rt, &stretch, &[seq, time_dim])?;
        let proj_w = self.stage("visual.patch_embed.proj.weight", &[hidden, time_dim])?;
        let proj_b = self.stage("visual.patch_embed.proj.bias", &[hidden])?;
        let proj = tmatf(&patch_t, &proj_w)?;
        let x = tcol_add(&proj, &proj_b)?;

        // Pos embed: the square table interpolated to this image's grid, kept
        // on the host (the interpolation is a per-request host pass).
        let side = vision::isqrt(cfg.num_position_embeddings).ok_or_else(|| {
            format!(
                "num_position_embeddings {} is not square",
                cfg.num_position_embeddings
            )
        })?;
        let pos = self.dev.pos_embed.clone();
        if pos.len() != cfg.num_position_embeddings * hidden {
            return Err("pos_embed weight does not match the vision config".into());
        }
        let pos = if side * side == seq {
            pos
        } else {
            vision::interpolate_grid(&pos, side, side, gw, gh, hidden)
        };
        let pos_t = upload_f32(&self.rt, &pos, &[seq, hidden])?;
        tadd(&x, &pos_t)
    }

    /// The device forward on a normalized CHW picture: patch embed, pos embed,
    /// the ViT blocks, then the merger. Shapes and validation mirror
    /// `vision::encode`.
    fn encode_pixels(&self, pixels: &[f32], h: usize, w: usize) -> R<Vec<Vec<f32>>> {
        let cfg = &self.config;
        let merge = cfg.spatial_merge_size;
        let hidden = cfg.hidden_size;
        let p = cfg.patch_size;
        let gh = h / p;
        let gw = w / p;
        let seq = gh * gw;
        let mut x = self.patch_pos(pixels, h, w)?;

        if cfg.hidden_act != "gelu_pytorch_tanh" && cfg.hidden_act != "gelu" {
            return Err(format!("unsupported vision hidden_act {}", cfg.hidden_act));
        }

        let heads = self.config.num_heads;
        for li in 0..self.dev.depth {
            x = self.block(&x, li, heads)?;
        }

        // Merger: per-token LayerNorm, merge^2 consecutive tokens concatenated,
        // fc1 -> GELU -> fc2, then one host download.
        let groups = seq / (merge * merge);
        if groups == 0 || groups * (merge * merge) != seq {
            return Err(format!(
                "grid {gh}x{gw} does not split into {merge}x{merge} merge groups"
            ));
        }
        let mut merge_idx: Vec<i32> = Vec::with_capacity(groups * merge * merge);
        for gr in 0..groups {
            for k in 0..merge * merge {
                let row = (gr / (gw / merge)) * merge + k / merge;
                let col = (gr % (gw / merge)) * merge + k % merge;
                merge_idx.push((row * gw + col) as i32);
            }
        }
        let idx_t = upload_i32(&self.rt, &merge_idx)?;
        let gathered = tgather(&x, &idx_t)?;
        let in_dim = merge * merge * hidden;
        let mid = self
            .dev
            .host
            .get("visual.merger.linear_fc1.weight")
            .ok_or_else(|| "missing visual.merger.linear_fc1.weight".to_string())?
            .len()
            / in_dim;
        // Per-token norm first (token width = hidden), then the merge concat.
        let m_g = self.stage("visual.merger.norm.weight", &[hidden])?;
        let m_b = self.stage("visual.merger.norm.bias", &[hidden])?;
        let ln = layer_norm(&gathered, &m_g, &m_b, &self.dev.ones)?;
        let joined = tresh(&ln, &[groups, merge * merge * hidden])?;

        let m_w1 = self.stage("visual.merger.linear_fc1.weight", &[mid, in_dim])?;
        let m_b1 = self.stage("visual.merger.linear_fc1.bias", &[mid])?;
        let midt = tmatf(&joined, &m_w1)?;
        let midt = tcol_add(&midt, &m_b1)?;
        let midt = gelu(&midt)?;

        let m_w2 = self.stage(
            "visual.merger.linear_fc2.weight",
            &[cfg.out_hidden_size, mid],
        )?;
        let m_b2 = self.stage("visual.merger.linear_fc2.bias", &[cfg.out_hidden_size])?;
        let out = tmatf(&midt, &m_w2)?;
        let out = tcol_add(&out, &m_b2)?;
        let flat = thost(&out)?;
        let out_dim = m_w2.shape()[0];
        Ok(flat.chunks(out_dim).map(|r| r.to_vec()).collect())
    }

    /// One ViT block (pre-norm): LN -> full attention -> residual -> LN ->
    /// GELU MLP -> residual. Everything runs in f32; see the module header.
    fn block(&self, x: &Tensor, li: usize, heads: usize) -> R<Tensor> {
        let seq = x.shape()[0];
        let dim = x.shape()[1];
        let hd = dim / heads;
        let pfx = format!("visual.blocks.{li}");
        let inter = self.config.intermediate_size;

        let ln1_g = self.stage(&format!("{pfx}.norm1.weight"), &[dim])?;
        let ln1_b = self.stage(&format!("{pfx}.norm1.bias"), &[dim])?;
        let a = layer_norm(x, &ln1_g, &ln1_b, &self.dev.ones)?;

        let qkv_w = self.stage(&format!("{pfx}.attn.qkv.weight"), &[3 * dim, dim])?;
        let qkv_b = self.stage(&format!("{pfx}.attn.qkv.bias"), &[3 * dim])?;
        let qw = tnarrow(&qkv_w, 0, 0, dim)?;
        let kw = tnarrow(&qkv_w, 0, dim, dim)?;
        let vw = tnarrow(&qkv_w, 0, 2 * dim, dim)?;
        let qb = tnarrow(&qkv_b, 0, 0, dim)?;
        let kb = tnarrow(&qkv_b, 0, dim, dim)?;
        let vb = tnarrow(&qkv_b, 0, 2 * dim, dim)?;
        let q = tcol_add(&tmatf(&a, &qw)?, &qb)?;
        let k = tcol_add(&tmatf(&a, &kw)?, &kb)?;
        let v = tcol_add(&tmatf(&a, &vw)?, &vb)?;

        let qf = heads3(&q, seq, heads, hd)?;
        let kf = heads3(&k, seq, heads, hd)?;
        let vf = heads3(&v, seq, heads, hd)?;
        let ktr = tcont(&tperm(&kf, &[0, 2, 1])?)?;
        let scale = 1.0 / (hd as f32).sqrt();
        let scores = tbmm(&qf, &ktr)?;
        // Softmax runs over a [rows, cols] view of the batched scores.
        let scores = tresh(&scores, &[heads * seq, seq])?;
        let probs3 = tresh(&tsoft(&tsc(&scores, scale)?)?, &[heads, seq, seq])?;
        let ctx = tbmm(&probs3, &vf)?;
        let ctx = tresh(&tcont(&tperm(&ctx, &[1, 0, 2])?)?, &[seq, dim])?;

        let proj_w = self.stage(&format!("{pfx}.attn.proj.weight"), &[dim, dim])?;
        let proj_b = self.stage(&format!("{pfx}.attn.proj.bias"), &[dim])?;
        let attn = tcol_add(&tmatf(&ctx, &proj_w)?, &proj_b)?;
        let y = tadd(x, &attn)?;

        let ln2_g = self.stage(&format!("{pfx}.norm2.weight"), &[dim])?;
        let ln2_b = self.stage(&format!("{pfx}.norm2.bias"), &[dim])?;
        let a2 = layer_norm(&y, &ln2_g, &ln2_b, &self.dev.ones)?;

        let fc1_w = self.stage(&format!("{pfx}.mlp.linear_fc1.weight"), &[inter, dim])?;
        let fc1_b = self.stage(&format!("{pfx}.mlp.linear_fc1.bias"), &[inter])?;
        let mid = tcol_add(&tmatf(&a2, &fc1_w)?, &fc1_b)?;
        let mid = gelu(&mid)?;

        let fc2_w = self.stage(&format!("{pfx}.mlp.linear_fc2.weight"), &[dim, inter])?;
        let fc2_b = self.stage(&format!("{pfx}.mlp.linear_fc2.bias"), &[dim])?;
        let out = tcol_add(&tmatf(&mid, &fc2_w)?, &fc2_b)?;
        tadd(&y, &out)
    }
}

/// `[seq, heads*hd] -> [heads, seq, hd]`, contiguous, ready for `bmm`.
fn heads3(t: &Tensor, seq: usize, heads: usize, hd: usize) -> R<Tensor> {
    let b = tresh(t, &[seq, heads, hd])?;
    tcont(&tperm(&b, &[1, 0, 2])?)
}

/// GELU (tanh approximation) in f32: `x * sigmoid(2c (x + 0.044715 x^3))`,
/// matching `vision::gelu`.
fn gelu(x: &Tensor) -> R<Tensor> {
    let x3 = tmul(&tmul(x, x)?, x)?;
    let inner = tadd(x, &tsc(&x3, GELU_C2)?)?;
    let s = tsc(&inner, GELU_K)?;
    let sig = io(s.sigmoid())?;
    tmul(x, &sig)
}

/// LayerNorm over the last axis of a f32 `[rows, hidden]` tensor: the per-row
/// mean broadcast through an outer product with a ones column, then the cell
/// variance of the centered data (never `E[x^2] - mean^2`, which cancels
/// catastrophically when a token's mean dominates its variance).
fn layer_norm(x: &Tensor, g: &Tensor, b: &Tensor, ones: &Tensor) -> R<Tensor> {
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    let inv_d = 1.0 / cols as f32;
    let sum = tsum(x)?;
    let mean = tsc(&sum, inv_d)?;
    let shift = tsc(&mean, -1.0)?;
    let offset = tmatf(&tview(&shift, &[rows, 1])?, ones)?;
    let centered = tadd(x, &offset)?;
    let var = tsc(&tsum(&tmul(&centered, &centered)?)?, inv_d)?;
    let inv = trecip(&tsqrt(&tasc(&var, EPS)?)?)?;
    let scaled = tcol_mul(&trow_mul(&centered, &inv)?, g)?;
    tcol_add(&scaled, b)
}

/// Build the device vision tower when the checkpoint declares one and the
/// cudarc runtime is open. The widened f32 weights are cached on the host on
/// first use, so a repeat build pays only the H2D upload.
pub fn build_device_vision(
    config_json: &Value,
    index: Arc<crate::infrastructure::ftw::FtwIndex>,
    reader: Arc<dyn crate::domain::weights::WeightsReader>,
    rt: Runtime,
    cache_key: &str,
) -> R<Option<Arc<dyn crate::domain::model::VisionTower>>> {
    let Some(vc) = config_json.get("vision_config") else {
        return Ok(None);
    };
    let id = config_json
        .get("image_token_id")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| "vision_config present but image_token_id is not a u32".to_string())?;
    let vcfg = parse_vision_config(vc).map_err(|e| e.to_string())?;
    if !vcfg.deepstack_visual_indexes.is_empty() {
        return Err("deepstack visual indexes are not supported".into());
    }
    let cfg = &vcfg;
    let hidden = cfg.hidden_size;
    let in_dim = hidden * cfg.spatial_merge_size * cfg.spatial_merge_size;

    // Host-side cache of the widened f32 weights and their pinned mirror:
    // load, widen and page-lock once per process.
    let host = host_vision_weights(index.clone(), reader.clone(), cache_key, rt.driver())?;

    // Validate the merger shapes against the host cache (cheap, no upload).
    let merger_w1 = host
        .get("visual.merger.linear_fc1.weight")
        .ok_or_else(|| "missing visual.merger.linear_fc1.weight".to_string())?;
    if merger_w1.len() % (2 * in_dim) != 0 {
        return Err("merger fc1 does not match the vision config".into());
    }
    let mid = merger_w1.len() / in_dim;
    let merger_w2 = host
        .get("visual.merger.linear_fc2.weight")
        .ok_or_else(|| "missing visual.merger.linear_fc2.weight".to_string())?;
    if merger_w2.len() != cfg.out_hidden_size * mid {
        return Err("merger fc2 does not match the vision config".into());
    }
    let merger_b1 = host
        .get("visual.merger.linear_fc1.bias")
        .ok_or_else(|| "missing visual.merger.linear_fc1.bias".to_string())?;
    if merger_b1.len() != mid {
        return Err("merger fc1 bias does not match".into());
    }
    let merger_b2 = host
        .get("visual.merger.linear_fc2.bias")
        .ok_or_else(|| "missing visual.merger.linear_fc2.bias".to_string())?;
    if merger_b2.len() != cfg.out_hidden_size {
        return Err("merger fc2 bias does not match".into());
    }
    let merger_g = host
        .get("visual.merger.norm.weight")
        .ok_or_else(|| "missing visual.merger.norm.weight".to_string())?;
    if merger_g.len() != hidden {
        return Err("merger norm weight does not match".into());
    }
    let merger_b = host
        .get("visual.merger.norm.bias")
        .ok_or_else(|| "missing visual.merger.norm.bias".to_string())?;
    if merger_b.len() != hidden {
        return Err("merger norm bias does not match".into());
    }

    let pos_embed = host
        .get("visual.pos_embed.weight")
        .ok_or_else(|| "missing visual.pos_embed.weight".to_string())?
        .to_vec();
    let expected_pos = cfg.num_position_embeddings * hidden;
    if pos_embed.len() != expected_pos {
        return Err(format!(
            "pos_embed weight does not match the vision config: expected {expected_pos}, got {}",
            pos_embed.len()
        ));
    }

    // Size the device ring to the largest single weight tensor, doubled for a
    // two-slot ring. Nothing else about the tower is device-resident.
    let mut max_tensor: usize = 0;
    for v in host.map.values() {
        if v.len() > max_tensor {
            max_tensor = v.len();
        }
    }
    if max_tensor == 0 {
        return Err("vision host cache is empty".into());
    }
    let ring_elems = max_tensor * 2;
    let ring = rt
        .zeros(
            &[ring_elems],
            crate::infrastructure::cudarc::TensorDType::F32,
        )
        .map_err(|e| e.to_string())?;
    let ones = upload_f32(&rt, &vec![1.0f32; hidden], &[hidden, 1])?;

    Ok(Some(Arc::new(Qwen3_6VisionCudarc {
        config: vcfg.clone(),
        rt,
        image_token_id: id,
        dev: DevWeights {
            async_stage: host.pinned.is_some(),
            host,
            ring,
            max_tensor,
            slot: std::sync::atomic::AtomicUsize::new(0),
            ones,
            depth: cfg.depth,
            pos_embed,
        },
    })))
}

/// Host-side cache of the widened f32 vision weights.
struct HostVisionWeights {
    map: HashMap<String, Vec<f32>>,
    // The page-locked mirror and its fixed source ranges live with the pageable
    // cache so the page-lock is paid once per process, not once per image
    // request (the device tower is built on demand for every image).
    pinned: Option<crate::infrastructure::cuda_driver::PinnedBuf>,
    offsets: HashMap<String, (usize, usize)>,
}

impl HostVisionWeights {
    fn get(&self, name: &str) -> Option<&[f32]> {
        self.map.get(name).map(|v| v.as_slice())
    }
}

/// Lay every widened weight back to back in name order so `stage` can issue
/// one DMA read from a fixed pinned source range per tensor.
fn staging_layout(map: &HashMap<String, Vec<f32>>) -> (usize, HashMap<String, (usize, usize)>) {
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    let mut cursor = 0;
    let mut offsets = HashMap::new();
    for name in names {
        let len = map[name].len();
        offsets.insert(name.clone(), (cursor, len));
        cursor += len;
    }
    (cursor, offsets)
}

type CachedHostVision = Option<(String, Arc<HostVisionWeights>)>;

static HOST_VISION_WEIGHTS: OnceLock<Mutex<CachedHostVision>> = OnceLock::new();

fn host_vision_weights(
    index: Arc<crate::infrastructure::ftw::FtwIndex>,
    reader: Arc<dyn crate::domain::weights::WeightsReader>,
    cache_key: &str,
    driver: &std::sync::Arc<crate::infrastructure::cuda_driver::Driver>,
) -> R<Arc<HostVisionWeights>> {
    let mutex = HOST_VISION_WEIGHTS.get_or_init(|| Mutex::new(None));
    let mut guard = mutex.lock().map_err(|e| e.to_string())?;
    if let Some((key, cached)) = &*guard
        && key == cache_key
    {
        return Ok(cached.clone());
    }
    let vw = crate::models::qwen3_6::weights::VisionWeights::load(&index, reader.as_ref())
        .map_err(|e| e.to_string())?;
    let mut map = HashMap::new();
    for name in vw.names() {
        let bytes = vw.bytes(&name).ok_or_else(|| format!("missing {name}"))?;
        if bytes.len() % 2 != 0 {
            return Err(format!("odd byte length for {name}"));
        }
        let vals: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect();
        map.insert(name, vals);
    }
    let (total_elems, offsets) = staging_layout(&map);
    let want_async = std::env::var("FERRUM_VISION_ASYNC_STAGE")
        .map(|v| v != "0")
        .unwrap_or(true)
        && driver.batch_copy_available();
    let pinned = if want_async {
        match driver.alloc_pinned(total_elems * 4) {
            Ok(mut buf) => {
                let bytes = buf.as_mut_slice();
                for (name, (offset, len)) in &offsets {
                    let vals = &map[name];
                    let at = offset * 4;
                    bytes[at..at + len * 4].copy_from_slice(unsafe {
                        std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), len * 4)
                    });
                }
                Some(buf)
            }
            Err(_) => None,
        }
    } else {
        None
    };
    let cached = Arc::new(HostVisionWeights {
        map,
        pinned,
        offsets,
    });
    *guard = Some((cache_key.to_string(), cached.clone()));
    Ok(cached)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(entries: &[(&str, usize)]) -> HashMap<String, Vec<f32>> {
        entries
            .iter()
            .map(|(name, len)| ((*name).to_string(), vec![0.0f32; *len]))
            .collect()
    }

    #[test]
    fn the_pinned_staging_layout_is_contiguous_and_non_overlapping() {
        let host = host(&[("z.weight", 5), ("a.bias", 3), ("m.weight", 7)]);
        let (total, offsets) = staging_layout(&host);
        assert_eq!(total, 15);
        assert_eq!(offsets["a.bias"], (0, 3));
        assert_eq!(offsets["m.weight"], (3, 7));
        assert_eq!(offsets["z.weight"], (10, 5));
    }

    #[test]
    fn the_pinned_staging_layout_handles_an_empty_weight() {
        let host = host(&[("a", 0), ("b", 4)]);
        let (total, offsets) = staging_layout(&host);
        assert_eq!(total, 4);
        assert_eq!(offsets["a"], (0, 0));
        assert_eq!(offsets["b"], (0, 4));
    }
}
