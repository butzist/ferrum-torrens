// MTP draft head: one full-attention decoder layer that turns
// (embed(token_{p+1}), hidden_p) into a draft hidden, then the shared lm_head.
// The device path is `forward_cudarc::draft_forward`; this host version is the
// independent numeric oracle for the draft layer's own weights (`draft.*`) and
// its `draft_*#L00000` expert banks. It runs one row at a given position, so a
// gate at position zero exercises self-attention only; draft KV history is the
// device path's own concern.

use crate::domain::model::ModelParams;
use crate::domain::weights::WeightsReader;
use crate::infrastructure::ftw::FtwIndex;
use crate::models::qwen3_6::forward::{Ctx, bf16_full_attention, moe_block_at, rms_norm};
use crate::models::qwen3_6::weights::DenseWeights;

/// The draft layer's output for one row: the `draft.norm` hidden the refresh
/// pass reads back, and the shared head's logits.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftRow {
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
}

fn decode_bf16(src: &[u8], n: usize) -> Vec<f32> {
    (0..n.min(src.len() / 2))
        .map(|i| {
            crate::domain::numerics::bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))
        })
        .collect()
}

fn matmul(w: &[f32], x: &[f32], out_rows: usize, in_cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_rows];
    for i in 0..out_rows {
        let mut s = 0.0f32;
        for j in 0..in_cols {
            s += w[i * in_cols + j] * x[j];
        }
        out[i] = s;
    }
    out
}

/// One draft row at `position`: returns its final-norm hidden and the logits
/// the shared head answers with.
#[allow(clippy::too_many_arguments)]
pub fn draft_row(
    params: &ModelParams,
    dense: &DenseWeights,
    index: &FtwIndex,
    reader: &dyn WeightsReader,
    prev_hidden: &[f32],
    token: u32,
    position: u32,
) -> Result<DraftRow, String> {
    draft_row_with(
        params,
        dense,
        index,
        reader,
        prev_hidden,
        token,
        position,
        true,
    )
}

/// [`draft_row`] with the routed-expert sum optional, so a gate can isolate the
/// shared expert from the `draft_*` expert banks.
#[allow(clippy::too_many_arguments)]
pub fn draft_row_with(
    params: &ModelParams,
    dense: &DenseWeights,
    index: &FtwIndex,
    reader: &dyn WeightsReader,
    prev_hidden: &[f32],
    token: u32,
    position: u32,
    routed_experts: bool,
) -> Result<DraftRow, String> {
    let ctx = Ctx {
        params,
        dense,
        index,
        reader,
    };
    let h = params.hidden_size;
    if prev_hidden.len() != h {
        return Err(format!(
            "the draft row needs a {h}-wide hidden, got {}",
            prev_hidden.len()
        ));
    }

    // embed
    let emb = ctx
        .dense("model.embed_tokens.weight")
        .map_err(|e| e.to_string())?;
    let mut embeds = vec![0.0f32; h];
    let row = token as usize * h;
    for k in 0..h {
        embeds[k] = crate::domain::numerics::bf16_to_f32(u16::from_le_bytes([
            emb[2 * (row + k)],
            emb[2 * (row + k) + 1],
        ]));
    }

    // pre-fc norms (the converter bakes the GemmaPlusOne shift in)
    let n1_raw = ctx
        .dense("draft.pre_fc_norm_embedding.weight")
        .map_err(|e| e.to_string())?;
    let n2_raw = ctx
        .dense("draft.pre_fc_norm_hidden.weight")
        .map_err(|e| e.to_string())?;
    let w1 = decode_bf16(n1_raw, h);
    let w2 = decode_bf16(n2_raw, h);
    let ne = rms_norm(&embeds, &w1, params.rms_norm_eps, h);
    let nh = rms_norm(prev_hidden, &w2, params.rms_norm_eps, h);

    // fc: [h, 2h]
    let fc_raw = ctx.dense("draft.fc.weight").map_err(|e| e.to_string())?;
    let fc_w = decode_bf16(fc_raw, h * 2 * h);
    let mut cat = vec![0.0f32; 2 * h];
    cat[..h].copy_from_slice(&ne);
    cat[h..].copy_from_slice(&nh);
    let x = matmul(&fc_w, &cat, h, 2 * h);

    // one decoder layer (layer 0, full attention) from the draft's own weights
    let in_raw = ctx
        .dense("draft.layers.0.input_layernorm.weight")
        .map_err(|e| e.to_string())?;
    let in_w = decode_bf16(in_raw, h);
    let h1 = rms_norm(&x, &in_w, params.rms_norm_eps, h);
    let positions = [position];
    let attn_out = bf16_full_attention(&ctx, &h1, "draft.layers.0", 1, &positions, None)
        .map_err(|e| e.to_string())?;

    let mut sum2 = vec![0.0f32; h];
    for i in 0..h {
        sum2[i] = attn_out[i] + x[i];
    }
    let post_raw = ctx
        .dense("draft.layers.0.post_attention_layernorm.weight")
        .map_err(|e| e.to_string())?;
    let post_w = decode_bf16(post_raw, h);
    let h2 = rms_norm(&sum2, &post_w, params.rms_norm_eps, h);

    // The draft router and shared expert are its own; routed experts come from
    // the draft's `draft_*#L00000` banks, as on the device.
    let xout = moe_block_at(
        &ctx,
        &h2,
        "draft.layers.0",
        0,
        1,
        "draft_",
        true,
        routed_experts,
    )
    .map_err(|e| e.to_string())?;

    let norm_raw = ctx.dense("draft.norm.weight").map_err(|e| e.to_string())?;
    let norm_w = decode_bf16(norm_raw, h);
    let mut residual = sum2;
    for i in 0..h {
        residual[i] += xout[i];
    }
    let final_hidden = rms_norm(&residual, &norm_w, params.rms_norm_eps, h);

    // lm_head (shared with the target) -> logits
    let lm = ctx.dense("lm_head.weight").map_err(|e| e.to_string())?;
    let lm_scale = ctx
        .dense("lm_head.weight_scale")
        .map_err(|e| e.to_string())?;
    let lm_global = ctx
        .dense("lm_head.weight_global")
        .map_err(|e| e.to_string())?;
    let vocab = params.vocab_size;
    let wmat = crate::domain::dequant::nvfp4(lm, vocab, h, lm_scale, lm_global);
    let mut logits = vec![0.0f32; vocab];
    for v in 0..vocab {
        let mut s = 0.0f32;
        for k in 0..h {
            s += wmat[v * h + k] * final_hidden[k];
        }
        logits[v] = s;
    }
    Ok(DraftRow {
        hidden: final_hidden,
        logits,
    })
}
