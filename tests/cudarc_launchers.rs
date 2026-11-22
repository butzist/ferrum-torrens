// Gated kernel gates for the cudarc-native GDN launchers: the fused conv,
// the fused decode recurrence and the prefill triangular solve, each compared
// against a plain scalar CPU implementation of the same math.
//
//   cargo test --release --features cudarc --test cudarc_launchers \
//     -- --ignored --nocapture --test-threads=1
//
// (needs a CUDA device; reads only the FTW config for the model geometry.)

#![cfg(feature = "cudarc")]

use ferrum_torrens::infrastructure::cuda_gdn::GdnDecode;
use ferrum_torrens::infrastructure::cuda_linear::{Fp8Linear, set_fp8_small_m};
use ferrum_torrens::infrastructure::cudarc::{Runtime, TensorDType};
use ferrum_torrens::infrastructure::device::Device;
use half::bf16;

const FTW_DIR: &str = ".model-cache/Qwen3.6-35B-A3B-NVFP4.ftw";

fn data(n: usize, salt: u64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(salt);
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn narrow(values: &[f32]) -> Vec<bf16> {
    values.iter().map(|v| bf16::from_f32(*v)).collect()
}

fn widen(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|v| v.to_f32()).collect()
}

fn half(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(|v| v * 0.5).collect()
}

fn open() -> Option<Runtime> {
    match Runtime::open(0) {
        Ok(rt) => Some(rt),
        Err(e) => {
            eprintln!("skipping: no cudarc runtime: {e}");
            None
        }
    }
}

fn params() -> ferrum_torrens::domain::model::ModelParams {
    let cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{FTW_DIR}/config.json")).unwrap())
            .unwrap();
    ferrum_torrens::models::qwen3_6::config::parse_text_config(&cfg["text_config"]).unwrap()
}

fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
#[ignore = "needs a CUDA device"]
fn conv_decode_matches_the_scalar_conv_and_silu() {
    let Some(rt) = open() else { return };
    let params = params();
    let (rows, conv_dim, k) = (2usize, 8192usize, params.linear_conv_kernel_dim);

    let x_host = narrow(&data(rows * conv_dim, 3));
    let w_host = narrow(&data(conv_dim * k, 5));

    let x = rt.from_slice_bf16(&x_host, &[rows, conv_dim]).unwrap();
    let w = rt.from_slice_bf16(&w_host, &[conv_dim, k]).unwrap();
    let state = rt
        .zeros(&[rows, conv_dim, k - 1], TensorDType::F32)
        .unwrap();
    let out = rt.zeros(&[rows, conv_dim], TensorDType::Bf16).unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    // SAFETY: every tensor is a live allocation on this runtime's stream and
    // sized for the committed conv cubin.
    unsafe { gdn.conv_decode(&x, &w, &state, &out) }.unwrap();
    rt.synchronize().unwrap();

    let xf = widen(&x_host);
    let wf = widen(&w_host);
    let mut want = vec![0.0f32; rows * conv_dim];
    for row in 0..rows {
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for j in 0..k {
                let val = if j + 1 == k {
                    xf[row * conv_dim + c]
                } else {
                    // The zeroed state is the K - 1 samples before this token.
                    0.0
                };
                acc += val * wf[c * k + j];
            }
            want[row * conv_dim + c] = bf16::from_f32(silu(acc)).to_f32();
        }
    }

    let got = out.to_host_f32().unwrap();
    let diff = max_abs(&got, &want);
    println!("conv_decode: {} values, max|d|={diff:.3e}", got.len());
    assert!(diff <= 1e-3, "conv_decode max|d|={diff:.3e} > 1e-3");
}

#[test]
#[ignore = "needs a CUDA device"]
fn conv_prefill_matches_the_scalar_chunk_conv_and_silu() {
    let Some(rt) = open() else { return };
    let params = params();
    let (conv_dim, k) = (8192usize, params.linear_conv_kernel_dim);
    let state_len = k - 1;
    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();

    let w_host = narrow(&half(data(conv_dim * k, 5)));
    let wf = widen(&w_host);
    let state_host = half(data(conv_dim * state_len, 13));

    for t in [130usize, 1] {
        let x_host = narrow(&half(data(t * conv_dim, 3)));
        let xf = widen(&x_host);
        let x = rt.from_slice_bf16(&x_host, &[t, conv_dim]).unwrap();
        let w = rt.from_slice_bf16(&w_host, &[conv_dim, k]).unwrap();
        let state = rt
            .from_slice_f32(&state_host, &[conv_dim, state_len])
            .unwrap();
        let out = rt.zeros(&[t, conv_dim], TensorDType::Bf16).unwrap();
        let new_state = rt.zeros(&[conv_dim, state_len], TensorDType::F32).unwrap();

        // SAFETY: every tensor is a live allocation on this runtime's stream,
        // sized for the committed conv prefill cubin, and `state` is read-only.
        unsafe { gdn.conv_prefill(&x, &w, &state, &out, &new_state) }.unwrap();
        rt.synchronize().unwrap();

        let width = state_len + t;
        let mut full = vec![0.0f32; conv_dim * width];
        for c in 0..conv_dim {
            let row = &mut full[c * width..(c + 1) * width];
            row[..state_len].copy_from_slice(&state_host[c * state_len..(c + 1) * state_len]);
            for i in 0..t {
                row[state_len + i] = xf[i * conv_dim + c];
            }
        }
        let mut want = vec![0.0f32; t * conv_dim];
        for c in 0..conv_dim {
            for i in 0..t {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += full[c * width + i + p] * wf[c * k + p];
                }
                want[i * conv_dim + c] = bf16::from_f32(silu(acc)).to_f32();
            }
        }
        let mut want_state = vec![0.0f32; conv_dim * state_len];
        for c in 0..conv_dim {
            let tail = &full[c * width + width - state_len..(c + 1) * width];
            want_state[c * state_len..(c + 1) * state_len].copy_from_slice(tail);
        }

        let got = out.to_host_f32().unwrap();
        let diff = max_abs(&got, &want);
        println!(
            "conv_prefill t={t}: {} values, max|d|={diff:.3e}",
            got.len()
        );
        assert!(diff <= 1e-3, "conv_prefill t={t} max|d|={diff:.3e} > 1e-3");

        let got_state = new_state.to_host_f32().unwrap();
        let state_diff = max_abs(&got_state, &want_state);
        println!("conv_prefill t={t} state: max|d|={state_diff:.3e}");
        assert!(
            state_diff <= 1e-3,
            "conv_prefill t={t} state max|d|={state_diff:.3e} > 1e-3"
        );
        assert_eq!(
            state.to_host_f32().unwrap(),
            state_host,
            "conv_prefill must not mutate the pre-chunk state"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn gdn_decode_matches_the_scalar_recurrence() {
    let Some(rt) = open() else { return };
    let params = params();
    let (k_heads, v_heads, k_dim, v_dim) = (
        params.linear_num_key_heads,
        params.linear_num_value_heads,
        params.linear_key_head_dim,
        params.linear_value_head_dim,
    );

    let q_host = narrow(&data(k_heads * k_dim, 11));
    let k_host = narrow(&data(k_heads * k_dim, 29));
    let v_host = narrow(&data(v_heads * v_dim, 47));
    let ba_host = narrow(&data(2 * v_heads, 59));
    let a_log_host = narrow(&data(v_heads, 61));
    let dt_bias_host = narrow(&data(v_heads, 67));

    let q = rt.from_slice_bf16(&q_host, &[1, k_heads, k_dim]).unwrap();
    let k = rt.from_slice_bf16(&k_host, &[1, k_heads, k_dim]).unwrap();
    let v = rt.from_slice_bf16(&v_host, &[1, v_heads, v_dim]).unwrap();
    let ba = rt.from_slice_bf16(&ba_host, &[1, 2 * v_heads]).unwrap();
    let a_log = rt.from_slice_bf16(&a_log_host, &[v_heads]).unwrap();
    let dt_bias = rt.from_slice_bf16(&dt_bias_host, &[v_heads]).unwrap();
    let state = rt
        .zeros(&[1, v_heads, k_dim, v_dim], TensorDType::F32)
        .unwrap();
    let out = rt.zeros(&[1, v_heads, v_dim], TensorDType::Bf16).unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    // SAFETY: every tensor is a live allocation on this runtime's stream and
    // sized for the committed GDN cubin, and the state is contiguous f32.
    unsafe { gdn.decode(&ba, &a_log, &dt_bias, &q, &k, &v, &state, &out) }.unwrap();
    rt.synchronize().unwrap();

    let qf = widen(&q_host);
    let kf = widen(&k_host);
    let vf = widen(&v_host);
    let baf = widen(&ba_host);
    let alf = widen(&a_log_host);
    let dtf = widen(&dt_bias_host);
    let mut want = vec![0.0f32; v_heads * v_dim];
    let mut want_state = vec![0.0f32; v_heads * k_dim * v_dim];
    let rep = v_heads / k_heads;
    let scale = 1.0 / (k_dim as f32).sqrt();
    for hv in 0..v_heads {
        let h = hv / rep;
        let qi = &qf[h * k_dim..(h + 1) * k_dim];
        let ki = &kf[h * k_dim..(h + 1) * k_dim];
        let vi = &vf[hv * v_dim..(hv + 1) * v_dim];
        let x = baf[v_heads + hv] + dtf[hv];
        let sp = x.max(0.0) + (-x.abs()).exp().ln_1p();
        let g = -alf[hv].exp() * sp;
        let beta = 1.0 / (1.0 + (-baf[hv]).exp());
        let qn: Vec<f32> = {
            let n = (qi.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            qi.iter().map(|v| v / n * scale).collect()
        };
        let kn: Vec<f32> = {
            let n = (ki.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            ki.iter().map(|v| v / n).collect()
        };

        // The state starts at zero, so this single-step update is the whole
        // recurrence's first token; keep the general decay/update form anyway.
        let decay = g.exp();
        let mut s = vec![0.0f32; k_dim * v_dim];
        for x in &mut s {
            *x *= decay;
        }
        let mut kv_mem = vec![0.0f32; v_dim];
        for kk in 0..k_dim {
            for d in 0..v_dim {
                kv_mem[d] += s[kk * v_dim + d] * kn[kk];
            }
        }
        let mut delta = vec![0.0f32; v_dim];
        for d in 0..v_dim {
            delta[d] = (vi[d] - kv_mem[d]) * beta;
        }
        for kk in 0..k_dim {
            for d in 0..v_dim {
                s[kk * v_dim + d] += kn[kk] * delta[d];
            }
        }
        want_state[hv * k_dim * v_dim..(hv + 1) * k_dim * v_dim].copy_from_slice(&s);
        for d in 0..v_dim {
            want[hv * v_dim + d] = (0..k_dim).map(|kk| s[kk * v_dim + d] * qn[kk]).sum();
        }
    }
    for v in &mut want {
        *v = bf16::from_f32(*v).to_f32();
    }

    let got = out.to_host_f32().unwrap();
    let diff = max_abs(&got, &want);
    println!("gdn_decode: {} values, max|d|={diff:.3e}", got.len());
    assert!(diff <= 2e-2, "gdn_decode max|d|={diff:.3e} > 2e-2");

    let state_host = state.to_host_f32().unwrap();
    let state_diff = max_abs(&state_host, &want_state);
    let updated = state_host.iter().any(|v| v.abs() > 1e-6);
    println!("gdn_decode state: max|d|={state_diff:.3e}, updated={updated}");
    assert!(updated, "gdn_decode did not update the recurrent state");
    assert!(
        state_diff <= 2e-2,
        "gdn_decode state max|d|={state_diff:.3e}"
    );
}

/// The pooled decode step (state addressed by device slot, no gather/scatter)
/// must be bit-identical to the gathered decode step on the same operands. This
/// is the gate for folding the recurrent-state gather/scatter into the kernel:
/// a single element difference here would drift every decode trajectory.
#[test]
#[ignore = "needs a CUDA device"]
fn gdn_decode_pool_matches_gathered_bit_for_bit() {
    let Some(rt) = open() else { return };
    let params = params();
    let (k_heads, v_heads, k_dim, v_dim) = (
        params.linear_num_key_heads,
        params.linear_num_value_heads,
        params.linear_key_head_dim,
        params.linear_value_head_dim,
    );
    // Two rows in distinct, non-trivial pool slots so a row/slot mixup shows up.
    let (rows, pool_slots) = (2usize, 5usize);
    let slot_ids = [3i32, 1];

    let q_host = narrow(&data(rows * k_heads * k_dim, 71));
    let k_host = narrow(&data(rows * k_heads * k_dim, 73));
    let v_host = narrow(&data(rows * v_heads * v_dim, 79));
    let ba_host = narrow(&data(rows * 2 * v_heads, 83));
    let a_log_host = narrow(&data(v_heads, 89));
    let dt_bias_host = narrow(&data(v_heads, 97));

    let q = rt
        .from_slice_bf16(&q_host, &[rows, k_heads, k_dim])
        .unwrap();
    let k = rt
        .from_slice_bf16(&k_host, &[rows, k_heads, k_dim])
        .unwrap();
    let v = rt
        .from_slice_bf16(&v_host, &[rows, v_heads, v_dim])
        .unwrap();
    let ba = rt.from_slice_bf16(&ba_host, &[rows, 2 * v_heads]).unwrap();
    let a_log = rt.from_slice_bf16(&a_log_host, &[v_heads]).unwrap();
    let dt_bias = rt.from_slice_bf16(&dt_bias_host, &[v_heads]).unwrap();
    let slots = rt.from_slice_i32(&slot_ids, &[rows]).unwrap();

    // The gathered path's initial state rows, then the same bytes placed at
    // `slot_ids` in a fresh slab for the pooled path.
    let state_host = data(rows * v_heads * k_dim * v_dim, 101);
    let state_gathered = rt
        .from_slice_f32(&state_host, &[rows, v_heads, k_dim, v_dim])
        .unwrap();
    let mut slab_host = data(pool_slots * v_heads * k_dim * v_dim, 103);
    let row_bytes = v_heads * k_dim * v_dim;
    for (r, slot) in slot_ids.iter().enumerate() {
        let start = *slot as usize * row_bytes;
        slab_host[start..start + row_bytes]
            .copy_from_slice(&state_host[r * row_bytes..(r + 1) * row_bytes]);
    }
    let slab = rt
        .from_slice_f32(&slab_host, &[pool_slots, v_heads, k_dim, v_dim])
        .unwrap();

    let out_gathered = rt
        .zeros(&[rows, v_heads, v_dim], TensorDType::Bf16)
        .unwrap();
    let out_pooled = rt
        .zeros(&[rows, v_heads, v_dim], TensorDType::Bf16)
        .unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    // SAFETY: every tensor is a live allocation on this runtime's stream and
    // sized for the committed cubin; slots name valid rows of the slab.
    unsafe {
        gdn.decode(
            &ba,
            &a_log,
            &dt_bias,
            &q,
            &k,
            &v,
            &state_gathered,
            &out_gathered,
        )
    }
    .unwrap();
    unsafe {
        gdn.decode_pool(
            &ba,
            &a_log,
            &dt_bias,
            &q,
            &k,
            &v,
            &slab,
            &slots,
            &out_pooled,
        )
    }
    .unwrap();
    rt.synchronize().unwrap();

    assert_eq!(
        out_pooled.to_host_f32().unwrap(),
        out_gathered.to_host_f32().unwrap(),
        "pooled GDN output differs from the gathered path"
    );
    let slab_after = slab.to_host_f32().unwrap();
    let state_after = state_gathered.to_host_f32().unwrap();
    for (r, slot) in slot_ids.iter().enumerate() {
        let start = *slot as usize * row_bytes;
        assert_eq!(
            &slab_after[start..start + row_bytes],
            &state_after[r * row_bytes..(r + 1) * row_bytes],
            "pooled GDN state row {r} differs from the gathered path"
        );
    }
}

/// The fused multi-row commit replay must land on exactly the same recurrent
/// state as the row-by-row decode it replaces. This is the S2 correctness gate:
/// the verify stashes post-conv k/v/ba and the commit advances one live slot.
#[test]
#[ignore = "needs a CUDA device"]
fn gdn_replay_matches_row_by_row_bit_for_bit() {
    let Some(rt) = open() else { return };
    let params = params();
    let (k_heads, v_heads, k_dim, v_dim) = (
        params.linear_num_key_heads,
        params.linear_num_value_heads,
        params.linear_key_head_dim,
        params.linear_value_head_dim,
    );
    let (rows, pool_slots, slot) = (3usize, 5usize, 2i32);
    let row_bytes = v_heads * k_dim * v_dim;

    let k_host = narrow(&data(rows * k_heads * k_dim, 113));
    let v_host = narrow(&data(rows * v_heads * v_dim, 127));
    let ba_host = narrow(&data(rows * 2 * v_heads, 131));
    let a_log_host = narrow(&data(v_heads, 137));
    let dt_bias_host = narrow(&data(v_heads, 139));
    let k = rt
        .from_slice_bf16(&k_host, &[rows, k_heads, k_dim])
        .unwrap();
    let v = rt
        .from_slice_bf16(&v_host, &[rows, v_heads, v_dim])
        .unwrap();
    let ba = rt.from_slice_bf16(&ba_host, &[rows, 2 * v_heads]).unwrap();
    let a_log = rt.from_slice_bf16(&a_log_host, &[v_heads]).unwrap();
    let dt_bias = rt.from_slice_bf16(&dt_bias_host, &[v_heads]).unwrap();
    let slot_t = rt.from_slice_i32(&[slot], &[1]).unwrap();

    let state_host = data(row_bytes, 149);
    let mut slab_host = data(pool_slots * row_bytes, 151);
    let start = slot as usize * row_bytes;
    slab_host[start..start + row_bytes].copy_from_slice(&state_host);
    let slab = rt
        .from_slice_f32(&slab_host, &[pool_slots, v_heads, k_dim, v_dim])
        .unwrap();
    let want = rt
        .from_slice_f32(&state_host, &[1, v_heads, k_dim, v_dim])
        .unwrap();
    let scratch = rt.zeros(&[1, v_heads, v_dim], TensorDType::Bf16).unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    for i in 0..rows {
        // SAFETY: all operands are live device tensors on this stream with the
        // cubin's one-row geometry; q is ignored by the recurrence under test.
        unsafe {
            gdn.decode(
                &ba.narrow(0, i, 1).unwrap(),
                &a_log,
                &dt_bias,
                &k.narrow(0, i, 1).unwrap(),
                &k.narrow(0, i, 1).unwrap(),
                &v.narrow(0, i, 1).unwrap(),
                &want,
                &scratch,
            )
        }
        .unwrap();
    }
    // SAFETY: the slab, slot and stashed operands are live on this stream and
    // sized for the committed replay cubin.
    unsafe { gdn.replay(&ba, &a_log, &dt_bias, &k, &v, &slab, &slot_t, rows) }.unwrap();
    rt.synchronize().unwrap();

    let got = slab.to_host_f32().unwrap();
    let want = want.to_host_f32().unwrap();
    let mismatches = got[start..start + row_bytes]
        .iter()
        .zip(&want[..row_bytes])
        .filter(|(a, b)| a != b)
        .count();
    let max_diff = got[start..start + row_bytes]
        .iter()
        .zip(&want[..row_bytes])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        mismatches, 0,
        "fused GDN replay state differs: {mismatches}/{row_bytes} elements, max |d|={max_diff:.3e}"
    );
}

/// The pooled conv step (state addressed by device slot, no gather/scatter)
/// must be bit-identical to the gathered conv step on the same operands. This
/// is the gate for folding the conv-state gather/scatter into the conv kernel:
/// a single element difference here would drift every decode trajectory.
#[test]
#[ignore = "needs a CUDA device"]
fn conv_decode_pool_matches_gathered_bit_for_bit() {
    let Some(rt) = open() else { return };
    let params = params();
    let (rows, conv_dim, k) = (2usize, 8192usize, params.linear_conv_kernel_dim);
    let (pool_slots, slot_ids) = (5usize, [3i32, 1]);

    let x_host = narrow(&data(rows * conv_dim, 107));
    let w_host = narrow(&data(conv_dim * k, 109));
    let x = rt.from_slice_bf16(&x_host, &[rows, conv_dim]).unwrap();
    let w = rt.from_slice_bf16(&w_host, &[conv_dim, k]).unwrap();
    let slots = rt.from_slice_i32(&slot_ids, &[rows]).unwrap();

    // The gathered path's initial windows, then the same bytes placed at
    // `slot_ids` in a fresh slab for the pooled path.
    let row_bytes = conv_dim * (k - 1);
    let state_host = data(rows * row_bytes, 113);
    let state_gathered = rt
        .from_slice_f32(&state_host, &[rows, conv_dim, k - 1])
        .unwrap();
    let mut slab_host = data(pool_slots * row_bytes, 127);
    for (r, slot) in slot_ids.iter().enumerate() {
        let start = *slot as usize * row_bytes;
        slab_host[start..start + row_bytes]
            .copy_from_slice(&state_host[r * row_bytes..(r + 1) * row_bytes]);
    }
    let slab = rt
        .from_slice_f32(&slab_host, &[pool_slots, conv_dim, k - 1])
        .unwrap();

    let out_gathered = rt.zeros(&[rows, conv_dim], TensorDType::Bf16).unwrap();
    let out_pooled = rt.zeros(&[rows, conv_dim], TensorDType::Bf16).unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    // SAFETY: every tensor is a live allocation on this runtime's stream and
    // sized for the committed cubin; slots name valid rows of the slab.
    unsafe { gdn.conv_decode(&x, &w, &state_gathered, &out_gathered) }.unwrap();
    unsafe { gdn.conv_decode_pool(&x, &w, &slab, &slots, &out_pooled) }.unwrap();
    rt.synchronize().unwrap();

    assert_eq!(
        out_pooled.to_host_f32().unwrap(),
        out_gathered.to_host_f32().unwrap(),
        "pooled conv output differs from the gathered path"
    );
    let slab_after = slab.to_host_f32().unwrap();
    let state_after = state_gathered.to_host_f32().unwrap();
    for (r, slot) in slot_ids.iter().enumerate() {
        let start = *slot as usize * row_bytes;
        assert_eq!(
            &slab_after[start..start + row_bytes],
            &state_after[r * row_bytes..(r + 1) * row_bytes],
            "pooled conv state row {r} differs from the gathered path"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn moe_stage_copy_matches_separate_copies_bit_for_bit() {
    let Some(rt) = open() else { return };
    let (nx, nw) = (2048usize, 8usize);
    let x_host = narrow(&data(nx, 211));
    let w_host = data(nw, 213);

    let x_src = rt.from_slice_bf16(&x_host, &[nx]).unwrap();
    let w_src = rt.from_slice_f32(&w_host, &[nw]).unwrap();
    let x_dst = rt.zeros(&[nx], TensorDType::Bf16).unwrap();
    let w_dst = rt.zeros(&[nw], TensorDType::F32).unwrap();

    rt.moe_stage_copy(&x_src, &x_dst, &w_src, &w_dst).unwrap();
    rt.synchronize().unwrap();

    assert_eq!(
        x_dst.to_host_f32().unwrap(),
        x_host.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        "fused MoE staging copy changed the bf16 activations"
    );
    assert_eq!(
        w_dst.to_host_f32().unwrap(),
        w_host,
        "fused MoE staging copy changed the f32 routing weights"
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn deinterleave_qnorm_matches_rmsnorm_bit_for_bit() {
    let Some(rt) = open() else { return };
    let params = params();
    let (t, qh, hd) = (2usize, params.num_q_heads, params.head_dim);
    let eps = 1e-6f32;

    let qg_host = narrow(&data(t * qh * 2 * hd, 221));
    let w_host = data(hd, 223);
    let qg = rt.from_slice_bf16(&qg_host, &[t, qh, 2, hd]).unwrap();
    let w = rt.from_slice_f32(&w_host, &[hd]).unwrap();

    // The old path: two strided copies followed by the committed rmsnorm cubin.
    let q_old = qg
        .select(2, 0)
        .unwrap()
        .reshape(&[t * qh, hd])
        .unwrap()
        .rms_norm_fused(&w, eps)
        .unwrap();
    let gate_old = qg.select(2, 1).unwrap().reshape(&[t * qh, hd]).unwrap();

    // The fused path.
    let q = rt.zeros(&[t, qh * hd], TensorDType::Bf16).unwrap();
    let gate = rt.zeros(&[t, qh * hd], TensorDType::Bf16).unwrap();
    rt.deinterleave_qnorm(&qg, &w, &q, &gate, eps).unwrap();
    rt.synchronize().unwrap();

    assert_eq!(
        q.to_host_f32().unwrap(),
        q_old.to_host_f32().unwrap(),
        "fused q de-interleave + norm differs from the old rmsnorm path"
    );
    assert_eq!(
        gate.to_host_f32().unwrap(),
        gate_old.to_host_f32().unwrap(),
        "fused gate de-interleave differs from the old strided copy"
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn moe_result_add_matches_copy_then_add_bit_for_bit() {
    let Some(rt) = open() else { return };
    let (tokens, hidden) = (1usize, 2048usize);
    let se_host = narrow(&data(tokens * hidden, 227));
    let routed_host = narrow(&data(tokens * hidden, 229));

    let se = rt.from_slice_bf16(&se_host, &[tokens, hidden]).unwrap();
    let routed = rt.from_slice_bf16(&routed_host, &[tokens, hidden]).unwrap();

    // The old path: copy the reduce into a fresh buffer, then add the shared
    // expert with the ADD_BF16 cubin.
    let routed_copy = rt.zeros(&[tokens, hidden], TensorDType::Bf16).unwrap();
    routed.copy_to(&routed_copy).unwrap();
    let old = se.add(&routed_copy).unwrap();

    // C2: the hand-off adds its reduce straight into the `se`-seeded
    // accumulator, skipping the copy (decision 192).
    let fused = se.add(&routed).unwrap();

    assert_eq!(
        fused.to_host_f32().unwrap(),
        old.to_host_f32().unwrap(),
        "fused MoE result add differs from the old copy-then-add path"
    );
}

#[test]
#[ignore = "needs a CUDA device"]
fn tri_solve_matches_forward_substitution() {
    let Some(rt) = open() else { return };
    let params = params();
    let (hv, n, dv) = (
        params.linear_num_value_heads,
        64usize,
        params.linear_value_head_dim,
    );

    let mut a_host = vec![0.0f32; hv * n * n];
    let raw = data(hv * n * n, 71);
    for h in 0..hv {
        for row in 0..n {
            for col in 0..row {
                a_host[(h * n + row) * n + col] = raw[(h * n + row) * n + col] * 0.5;
            }
        }
    }
    let rhs_host = data(hv * n * dv, 73);

    let a = rt.from_slice_f32(&a_host, &[hv, n, n]).unwrap();
    let rhs = rt.from_slice_f32(&rhs_host, &[hv, n, dv]).unwrap();
    let out = rt.zeros(&[hv, n, dv], TensorDType::F32).unwrap();

    let gdn = GdnDecode::new(Device::Cuda(0), &params, rt.raw_stream()).unwrap();
    // SAFETY: every tensor is a live contiguous f32 allocation on this
    // runtime's stream, and n fits the cubin's baked row tile.
    unsafe { gdn.tri_solve(&a, &rhs, &out) }.unwrap();
    rt.synchronize().unwrap();

    let mut want = vec![0.0f32; hv * n * dv];
    for h in 0..hv {
        for row in 0..n {
            for d in 0..dv {
                let mut acc = rhs_host[(h * n + row) * dv + d];
                for col in 0..row {
                    let aij = a_host[(h * n + row) * n + col];
                    acc -= aij * want[(h * n + col) * dv + d];
                }
                want[(h * n + row) * dv + d] = acc;
            }
        }
    }

    let got = out.to_host_f32().unwrap();
    let diff = max_abs(&got, &want);
    println!("tri_solve: {} values, max|d|={diff:.3e}", got.len());
    assert!(diff <= 1e-4, "tri_solve max|d|={diff:.3e} > 1e-4");
}

/// The small-M verify tile must be bit-identical to the 128-row tile at every
/// real projection shape: BLOCK_K and the K loop are unchanged, so the per-row
/// accumulation order cannot move. m=4 is the verify, m=16 the serving batch.
#[test]
#[ignore = "needs a CUDA device"]
fn fp8_small_m_gemm_matches_the_128_row_tile_bit_for_bit() {
    let Some(rt) = open() else { return };
    // gdn qkvz / gdn o / attn qkv / attn o, plus the tiny shape the S3 probe used.
    let shapes = [
        (128usize, 256usize),
        (12288, 2048),
        (2048, 4096),
        (5120, 2048),
    ];
    // Valid e4m3fn bytes; exact values do not matter, only that both tiles
    // consume the same weight and scale in the same K order.
    let codes = [0x38u8, 0x3c, 0xb8, 0x00, 0x30, 0x34];
    let fp8 = Fp8Linear::new(Device::Cuda(0), rt.raw_stream()).unwrap();

    for (n, k) in shapes {
        let w_bytes: Vec<u8> = (0..n * k).map(|i| codes[i % codes.len()]).collect();
        let scales: Vec<f32> = data(n, 223).iter().map(|v| v.abs() * 0.5 + 0.25).collect();
        let w = rt.from_slice_u8(&w_bytes, &[n, k]).unwrap();
        let scale = rt.from_slice_f32(&scales, &[n]).unwrap();

        for m in [4usize, 16usize] {
            let a = rt
                .from_slice_bf16(&narrow(&data(m * k, 211)), &[m, k])
                .unwrap();
            set_fp8_small_m(false);
            let big = rt.zeros(&[m, n], TensorDType::Bf16).unwrap();
            // SAFETY: all operands are live device tensors on this launcher's stream.
            unsafe { fp8.gemm(&a, &w, &scale, &big) }.unwrap();

            set_fp8_small_m(true);
            let small = rt.zeros(&[m, n], TensorDType::Bf16).unwrap();
            // SAFETY: as above; only the compiled tile differs.
            unsafe { fp8.gemm(&a, &w, &scale, &small) }.unwrap();
            set_fp8_small_m(true);

            rt.synchronize().unwrap();
            let want = big.to_host_f32().unwrap();
            let got = small.to_host_f32().unwrap();
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "fp8 m={m} n={n} k={k}: {} values, {bad} bit differences",
                m * n
            );
            assert_eq!(bad, 0, "m={m} n={n} k={k}: {bad}/{} bits differ", m * n);
        }
    }
}
