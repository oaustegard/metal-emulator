# erisinky decode path in the emulator

erisinky commit `dd2149b24b5899e8d584d9caa929cca3d27bbc2c` (`src/kernels.metal`, the single-token decode kernels).
Everything ran in the jail (`sh tools/erisinky/run_jailed.sh run_all.py [--flavour fast]`), seed-fixed inputs,
NumPy float64 references written from the kernels' own dequant code and ggml's block layouts. `checked` runs have
every check on; `fast` has none (and is a separate process: the runtime's kernel registry is process-global, so two
modules in one process would shadow each other). Times are one dispatch on this container, first call after
compile; use them as orders of magnitude.

Geometry is what `engine.rs` dispatches (threadgroups x threads per group). Where a weight matrix is hundreds of
megabytes the case dispatches a prefix of the grid (k_moe_gu x=4 of 288, k_moe_down 2 TGs of 576) over weights laid
out so the touched rows are real; k_mv / k_embed use real row widths (K = 2304). Error columns: max |got - ref|, and
|got - ref| / max(|ref|, 1% of max|ref|). `k_mv` with `epi=2` writes fp16, hence its 4e-4 relative error.

| case | kernel | geometry | max abs err | max rel err | diagnostics (checked, all checks on) | verdict | checked ms | fast ms |
|---|---|---|---|---|---|---|---|---|
| embed_q8_0 | k_embed | 2x1x1 TGs x 256 | 5.18e-07 | 1.8e-07 | none | correct, clean | 4.7 | 2.7 |
| embed_q4_K | k_embed | 2x1x1 TGs x 256 | 5.58e-07 | 1.3e-07 | none | correct, clean | 4.1 | 1.3 |
| mv_q4k | k_mv | 8x1x1 TGs x 128 | 6.75e-05 | 4.3e-06 | none | correct, clean | 12.7 | 1.8 |
| mv_q6k | k_mv | 8x1x1 TGs x 128 | 3.02e-05 | 4.4e-06 | none | correct, clean | 13.7 | 3.8 |
| mv_q8_0_half | k_mv | 8x1x1 TGs x 128 | 4.85e-02 | 4.4e-04 | none | correct, clean | 13.0 | 0.2 |
| mv_bf16_postconv | k_mv | 8x1x1 TGs x 128 | 8.65e-07 | 8.0e-06 | none | correct, clean | 12.1 | 0.2 |
| mv_q4k_router_topk | k_mv | 16x1x1 TGs x 128 | 5.26e-05 | 4.0e-06 | race/cross-threadgroup/RAW device L432 x30 | correct; emulator false positive (last-threadgroup-done fence idiom), xfail test_last_tg_idiom_reports_no_race | 59.5 | 0.7 |
| topk_plain | k_topk | 1x1x1 TGs x 32 | 1.91e-08 | 8.1e-08 | none | correct, clean | 0.3 | 0.2 |
| topk_trunc | k_topk | 1x1x1 TGs x 32 | 1.39e-08 | 5.4e-08 | none | correct, clean | 0.2 | 0.1 |
| norm | k_norm | 3x2x1 TGs x 256 | 3.57e-06 | 2.9e-07 | none | correct, clean | 8.8 | 0.1 |
| ctrl_down | k_ctrl_down | 32x2x1 TGs x 128 | 8.36e-07 | 8.1e-06 | none | correct, clean | 68.2 | 8.1 |
| ctrl_apply | k_ctrl_apply | 72x2x1 TGs x 256 | 6.61e-07 | 2.8e-06 | race/cross-threadgroup/RAW device L514 x2272; race/cross-threadgroup/RAW device L517 x18176; race/cross-threadgroup/WAW device L514 x2272 | correct; emulator false positive (last-threadgroup-done fence idiom), xfail test_last_tg_idiom_reports_no_race | 142.9 | 19.5 |
| mix | k_mix | 2x1x1 TGs x 768 | 1.03e-06 | 2.0e-05 | none | correct, clean | 20.5 | 6.1 |
| attn | k_attn | 2x8x1 TGs x 128 | 3.19e-06 | 1.3e-05 | race/cross-threadgroup/RAW device L789 x3072; race/cross-threadgroup/RAW device L788 x9216 | correct; emulator false positive (last-threadgroup-done fence idiom), xfail test_last_tg_idiom_reports_no_race | 78.9 | 3.0 |
| attn_combine | k_attn_combine | 24x1x1 TGs x 128 | 1.45e-07 | 1.5e-06 | none | correct, clean | 7.7 | 4.8 |
| moe_gu | k_moe_gu | 4x8x1 TGs x 128 | 1.37e-04 | 1.6e-05 | none | correct, clean | 23.4 | 0.6 |
| moe_down_q8_0 | k_moe_down | 2x1x1 TGs x 64 | 1.26e-05 | 1.4e-06 | none | correct, clean | 2.1 | 0.2 |
| moe_down_q5_0 | k_moe_down | 2x1x1 TGs x 64 | 1.11e-06 | 3.1e-06 | none | correct, clean | 1.6 | 0.1 |
| argmax1 | k_argmax1 | 4x1x1 TGs x 1024 | 0.00e+00 | 0.0e+00 | none | correct, clean | 15.9 | 20.5 |
| argmax2 | k_argmax2 | 1x1x1 TGs x 32 | 0.00e+00 | 0.0e+00 | none | correct, clean | 0.2 | 0.1 |
| loopcd_hidden | k_loopcd_hidden | 9x1x1 TGs x 256 | 2.56e-07 | 4.1e-07 | none | correct, clean | 4.9 | 1.8 |
| buf_copy_f32 | k_buf_copy_f32 | 6x1x1 TGs x 256 | 0.00e+00 | 0.0e+00 | none | correct, clean | 0.8 | 0.2 |
| lmhead_q6k_dual | k_lmhead_q6k_dual_f32 | 8x1x1 TGs x 128 | 4.51e-05 | 2.3e-06 | none | correct, clean | 14.7 | 0.3 |

## Findings

* **All 23 cases match their references** (max relative error 2e-5 for the float outputs; the integer and
  bit-exact outputs (argmax with a planted tie, token id, copied words, partial-index bits) match exactly).
  No real erisinky bug turned up in these kernels: no out-of-bounds access, no uninitialised read, no threadgroup
  race, no barrier divergence, in 23 dispatches with all checks on.
* **3 kernels report a device race that is an emulator false positive**: `k_mv` (post=1 router top-k),
  `k_ctrl_apply` (job with `norm_w >= 0`) and `k_attn` (split combine). All three use `last_tg()`
  (kernels.metal:79): each threadgroup writes its partials, bumps a device counter behind
  `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)`, and the threadgroup that reads
  `count == total-1` reads everyone's partials. That is the standard release/acquire handoff and is correct on
  hardware; the emulator does not model fences as release/acquire (DESIGN.md "Detector blind spots") and reports a
  cross-threadgroup RAW/WAW. The reported site is the earlier access (the writes at L432, L514/517, L788/789). The
  value computed is right. Minimal reproduction: `tests/msl/lasttg_fence.metal`, `tests/test_regressions.py`
  (`test_last_tg_idiom_reports_no_race`, xfail strict; `test_last_tg_idiom_computes_the_sum` passes).
* Emulator notes (no test, design level): (1) loading a `checked` and a `fast` module in one process makes the later
  one win for every kernel name (warning "registered twice"); drivers use one flavour per process. (2) The MPP
  headers (`MetalPerformancePrimitives.h` -> `msl/mpp.h`) were not in the tree yet, so `run_all.py` blanks the two
  tensor `#include` lines of `kernels.metal` (line numbers preserved); the decode kernels use no tensor ops.

## Not covered

The batched/prefill path (`batch.metal`, `prefill.metal`: `matmul2d`, `simdgroup_matrix`), the speculative
verify kernels, KV8 (`-DKV8=1`) and the multi-token variants of `k_mix`/`k_ctrl_*` beyond 2 tokens. `k_attn`
was run with static conv taps (`kdyn_off = -1`), `pad = 0` and the non-ring layout only; `k_loopcd_logits_*`,
`k_lmhead_q8_dual_f32` and `k_pack_k_i8` were not driven.

## Mac jobs

`validation/jobs/erisinky/*.json` (metal-job/1, validated with `gen_jobs.py check`) carry the same inputs as `data/*.bin`
(7.5 MB; random quantized blocks and activations generated by `common.py`, nothing derived from erisinky
source). They reference the kernel source as `erisinky/src/kernels.metal` next to the job, so on the Mac
clone erisinky at the commit above into `validation/jobs/erisinky/erisinky/` (git-ignored). `language` is 4.0
because the file includes the Metal 4 tensor headers.
