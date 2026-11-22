# Vision Encode Staging Benchmark (2026-11-22)

## Scope

Durable record for decision 204: replacing the vision tower's per-weight
blocking pageable H2D plus full `synchronize()` with a single pinned-source
async DMA per weight. Measured on the real Qwen3.6-35B-A3B-NVFP4 FTW checkpoint;
the correctness oracle is the host f32 tower.

## Environment

- Date: 2026-11-22 (A/B runs at 14:18-14:20 +01:00)
- Repo: `/home/work/Code/ext/ferrum-torrens`, commit `fc341c5` (decision 204),
  plus a follow-up that moves the page-lock into the process-level host-weight
  cache so it is paid once per process rather than once per image tower rebuild
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB (same device as the spec
  benchmark; no explicit power cap for this A/B)
- Model: `.model-cache/Qwen3.6-35B-A3B-NVFP4.ftw`
- Image: `gradient_png(384, 384)` from `tests/vision_cudarc_tower.rs`, which the
  tower's own resize maps to 49 visual tokens
- Process limit: one model-loading process at a time under
  `prlimit --as=68719476736`; `MemAvailable` checked before each rep and stayed
  above 26 GiB
- Harness: `tests/vision_cudarc_tower.rs::vision_encode_steady_state_timing`
  (`--ignored --nocapture --test-threads=1`), one warm-up encode then 5 timed
  encodes per process; the reported value is that process's median

## A/B design

`FERRUM_VISION_ASYNC_STAGE=0` keeps decision 157's blocking pageable path;
`=1` (default) uses the page-locked source and `cuMemcpyBatchAsync`. Each arm
ran six fresh processes in an order-balanced interleaving, then the interleaving
was mirrored. No other env changed between arms.

## Results

| run | order | sync medians (ms) | async medians (ms) | speedup |
|---|---|---|---:|---:|
| 1 | `0,1,1,0,0,1` | 436.4 / 523.3 / 486.1 | 193.3 / 193.5 / 194.6 | 2.51x |
| 2 | `1,0,0,1,1,0` | 495.2 / 484.8 / 532.7 | 193.6 / 202.6 / 206.7 | 2.44x |

- Combined medians: **490.6 -> 194.1 ms (2.53x, -60.4%)**
- Combined means: 493.1 -> 197.4 ms
- Per-process samples (run 1, sync): `[412, 424, 436, 516, 518]`,
  `[487, 514, 523, 537, 580]`, `[450, 478, 486, 497, 623]`
- Per-process samples (run 1, async): `[193, 193, 193, 194, 212]`,
  `[193, 193, 193, 194, 198]`, `[192, 192, 195, 201, 201]`
- The new figure matches decision 157's ~200 ms fully-resident tower, so the
  streamed design no longer pays a staging premium. The sync arm drifts upward
  across reps (436 -> 533); the interleaved async arm stays flat.
- Tower build after the follow-up: cold 2084 ms (FTW load + widen + page-lock),
  warm rebuild 1 ms. The pin lives in the cached host weights, so the cost is
  once per process even though each image rebuilds the device tower. Steady
  encode stayed at 194.0 ms after the follow-up.

## Correctness

`the_device_tower_matches_the_host_tower` on the final binary: mean row rel
error 1e-5 (bound 5e-4), max 2.8e-4 (bound 5e-3), 49 rows, device encode 213 ms
in that run. f32 weight values and GEMM order are unchanged.

## Commands

```bash
# Build once under the devshell (FERRUM_KERNEL_DIR is set there).
cargo test --release --features cudarc --test vision_cudarc_tower --no-run
BIN=target/release/build/ferrum-torrens/*/out/vision_cudarc_tower-*

# One rep; the A/B scripts alternate FERRUM_VISION_ASYNC_STAGE over 6 reps.
prlimit --as=68719476736 env \
  FERRUM_KERNEL_DIR=/home/work/Code/ext/ferrum-torrens \
  FERRUM_VISION_ASYNC_STAGE=1 FERRUM_VISION_BENCH_REPS=5 \
  "$BIN" vision_encode_steady_state_timing --ignored --nocapture --test-threads=1

# Correctness gate (also prints one device encode time after the host oracle).
prlimit --as=68719476736 "$BIN" the_device_tower_matches_the_host_tower \
  --ignored --nocapture --test-threads=1
```

Raw logs: `/tmp/opencode/vision-ab/ab1/`, `/tmp/opencode/vision-ab/ab2/`,
`/tmp/opencode/vision-ab/final-correctness.log` (ephemeral; this file is the
durable copy).
