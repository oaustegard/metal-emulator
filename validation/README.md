# Validation: jobs, Mac runs, comparison, timing model

A job is a JSON file naming a Metal source file, one kernel, a dispatch, input buffers and the outputs to
record. The same job runs on the Mac (`validation/mac/metal_run.swift`) and in the emulator.
`validation/compare.py` compares the outputs, `python3 -m metalemu.timing fit` fits the timing model to the
Mac's GPU times.

Two emulator runners: `python3 -m metalemu.cli run JOB` runs one job and prints its diagnostics and counters (`metalemu time JOB`
reports the emulator's own wall-clock time, not a GPU prediction). `validation/run_emulator.py JOB|BATCH|DIR ...` runs a batch and
writes the Mac's output layout (`results.json`, `<job>/<buffer>.bin`, `<job>/report.json` with the line counters the timing model
reads), so `compare.py` can diff it against the Mac or a reference. Use `run_emulator.py` for anything that is compared or timed.

    validation/gen_jobs.py        schema, validator, buffer generators, job generators, references
    validation/jobs/              job sets: calib/ (38 jobs + kernels.metal + reference.json), sweep/ (41), erisinky/ (23), probes/ (2)
    validation/mac/               metal_run.swift, README (what the M5 session runs), check.sh, stub/
    validation/run_emulator.py    runs jobs in the emulator, writes the Mac's output layout plus report.json
    validation/compare.py         per-job comparison, exit status nonzero on mismatch
    validation/data/metal-calib/  copies of the results of metal-calib (directory `metal-calib` of oaustegard/experiments,
                                  commit d258bc2) that the model is fitted to
    metalemu/timing.py            the timing model; metalemu/timing_constants.json its constants with provenance

## Job format `metal-job/1`

| field | meaning |
|---|---|
| `format` | `"metal-job/1"` |
| `name` | unique, `[A-Za-z0-9_.-]+`; the directory name under the `--out` directory |
| `source` | MSL file, relative to the job file (`..` is allowed in this field only) |
| `defines` | `{NAME: value}` preprocessor macros (optional) |
| `language` | MSL version such as `"3.2"` or `"4.0"` (optional; the Mac's macOS must know it) |
| `kernel` | function name |
| `dispatch` | `{mode: "threads"\|"threadgroups", grid: [x,y,z], threadgroup: [x,y,z]}` |
| `threadgroup_memory` | `{index: bytes}`, each a multiple of 16, at most 32768 |
| `buffers` | `{index: spec}`; spec is one of `{file}` (relative, no `..`), `{fill: GEN, count\|bytes, ...}`, `{inline: [[dtype, value], ...]}`, `{hex: "<hex digits of the bytes>"}` (small argument structs) |
| `outputs` | list of `{buffer, dtype, exact\|(rtol, atol), save_bytes?, check_indices?}` |
| `timing` | `{enabled: true, warmup: 2, reps: 9, inner: "auto"\|int, target_ms: 20, max_inner: 256}` |
| `meta` | free-form; the calib jobs record kind, family and parameters here |

Batch `metal-batch/1`: `{format, jobs: [paths or nested batch paths]}`; a directory without `batch.json`
means every job file in it. `validation/jobs/batch.json` lists calib and sweep (79 jobs); `erisinky/` is run separately
(it needs a checkout of the erisinky source, see `validation/jobs/erisinky/README.md`). Results `metal-results/1` (below). Reference `metal-reference/1`: per job, per
output, check values from a CPU reference. `python3 validation/gen_jobs.py check PATH` validates and reports
every problem at once; `generate` rewrites `calib/` and `sweep/` (`erisinky/` is written by `tools/erisinky/run_all.py`); `known --sync-swift FILE`
rewrites the known-value table (the first words and sha256 of generated buffers) in `metal_run.swift`.

Tolerances: `exact` compares bytes; otherwise `|a-b| <= atol + rtol*|b|`. `save_bytes` limits the bytes written
to `<job>/<buffer>.bin`; the sha256 always covers the whole buffer, so exact outputs stay checkable.

### Buffer generators (bit-identical in numpy and Swift)

All arithmetic is uint32 and wraps. `mix32(x)`: `x ^= x>>16; x *= 0x7feb352d; x ^= x>>15; x *= 0x846ca68b; x ^= x>>16`.
`rng_u32(seed, i) = mix32(mix32(i) ^ mix32(seed + 0x9E3779B9))`. Check: `rng_u32(1, 0..3) = 23064794, 32248e30, 5ea76a8f, 854ea50c` (hex).

| generator | element i |
|---|---|
| `zeros` | 0 |
| `constant_u32`, `constant_f32` | `value` |
| `arange_u32`, `arange_f32` | `start + i*step` |
| `random_u32` | `rng_u32(seed, i)`, `% mod` if given |
| `random_f32` | `float(int(r>>8) - 2^23) * 2^-23 * scale`, `r = rng_u32(seed, i)` |
| `random_f16` | the `random_f32` value rounded to half |
| `unit_f32` | `float(hash32(i) & 0xFFFF)/65536 - 0.5`; metal-calib's fill kernel. First words `bf000000, 3dc11000, bee7a800, 3efb0a00` |
| `unit_f16` | `unit_f32` rounded to half |

`hash32(i)` in uint32 arithmetic: `h = i*2654435761; h ^= h>>15; h *= 2246822519; h ^= h>>13`.
`metal_run --selftest` checks these in Swift; `check.sh` compares the Swift tool's buffer hashes with Python's.

### Timing semantics (as in `metal_bench.swift`, the Swift benchmark of metal-calib)

Functional run on fresh buffers first, then timing: 3 probe reps, `inner = min(max_inner, ceil(target_ms / max(one, 0.05)))`
(`one` is the median GPU time of one dispatch in ms from the probe; `inner` is 1 if `one >= target_ms`) dispatches per command buffer (one command buffer is a pass), `warmup` + `reps` command buffers. GPU time of a rep = `(gpuEndTime - gpuStartTime)*1000/inner` us.
Reported: median (the figure used), min, p90 (nearest rank), max.

### `results.json` (`metal-results/1`)

`{format, tool, tool_version, device, math_mode, timing_enabled, args, jobs: {name: {kernel, status, outputs: [{buffer, dtype, bytes,
saved_bytes, file, sha256, check_indices, checks}], timing: {gpu_us: {median,min,p90,max}, inner, reps}, error?}}}`, rewritten atomically after every job.
Status `ok`, `setup_error`, `compile_error` (compiler text verbatim in `error`), `pipeline_error`, `runtime_error`; a failed job does not stop the batch.
`metal_run` exits 0 if all ok, 3 if any job failed, 2 on usage, 1 fatal. `compare.py` exits 0 pass, 1 mismatch, 2 unreadable input, 3 nothing compared.

## Job sets

`calib/` ports the 24 kernels of metal-calib: tiny, fill f32/f16, copy (4/64/256 MB), triad (3 sizes), alu f32/f16/u32, tg_alu and tg_copy at
workgroup 32..1024, matvec f32/f16 with 1..8 columns. `reference.json` holds the CPU-reference check values: 25 taken from metal-calib's
cpu_reference.json, 13 closed forms. The three metal-calib Mac runs reproduce all 25 (`compare.py`). `sweep/` has 41 jobs (copy n=2^10..2^26,
alu with 2^5..2^21 threads, matvec rows 64..4096) that the Mac runs to separate the dispatch cost from memory latency and to pin the cache transition.
The root batch `validation/jobs/batch.json` lists calib and sweep (79 jobs); the other sets have their own batch files. `probes/` has two jobs whose answer only the Mac can give (`meta.mac_decides`; `probes/batch.json`): `probe_half_fma` compares scalar half `a*a+c`, half4 `av*av+cv` and `fma`, and `probe_half4_times_float` shows the type and precision of `half4 * float` (result size and bytes). The emulator's choices are in each job's `meta.emulator_expected`; they are not changed until the Mac has run them.
`erisinky/` has 23 decode-kernel jobs of the third-party erisinky engine, generated by `tools/erisinky/run_all.py`; their
references are in `tools/erisinky/cases.py`, not in `reference.json`.

The emulator runs the calib jobs except the 64 MB and 256 MB variants (34 of 38, about 2 minutes) and all 34 match the reference, including
`calib_alu_f16`, because half expressions round once per statement as Metal's fused multiply-add does (DESIGN.md, Decisions).

## Timing model (`metalemu/timing.py`)

`docs/DESIGN.md` "Timing model (WP-F)" owns the equations, the constants' meaning and the acceptance target. This section covers use and data.

Predict: `python3 -m metalemu.timing predict REPORT.json` takes the `<job>/report.json` that `run_emulator.py` writes (`--ops OPS.json` supplies op counts kept
in a separate file); `python3 -m metalemu.timing predict --job JOB.json [--measured RESULTS.json]` instead runs the job in the emulator (lines and ops counters on) and
predicts, printing the measured time from a Mac results file next to it if given. `python3 -m metalemu.cli predict JOB` is the same as `--job`.
Missing counters give `None` for that term and `lower_bound = True`, never zero. Constants without data behind them (`c_fp16`, `c_trans`,
`tg_bw_gbs`, `barrier_latency_ns`, `tg_concurrency`, `collective_latency_ns`, `simd_concurrency`, `atomic_ns`) have status `prior` in
`timing_constants.json`, appear in `prior_terms`, and are dropped with `--no-priors`. `latency_ns`, `l1_ns`, `mem_latency_us` and `chain_us` are fitted
(the sweep2 jobs below isolate them).

Op-count convention (`metalemu.timing_calib.analytic` is the hand-derived cross-check and supplies `ilp` and `lilp`): ALU instructions per thread; loop counters and
address arithmetic count as `int`; loads, stores and branches count for nothing (loads are counted apart, as `loads`); `ilp` is the instructions per iteration over the
iteration's critical path (the number of independent chains for a loop with one chain), `lilp` the loads a thread has in flight together (default `ilp`). The rate constants are tied to this convention.

Fit: `python3 -m metalemu.timing fit` fits the constants. `--runs` takes Mac result files, each the `results.json` that `metal_run` wrote on the Mac
(built and run as in `validation/mac/README.md`); the default is the three runs `validation/results/2026-12-12-m5max`, `validation/results/2026-12-13-m5max-bridge` and `validation/results/2026-12-13-m5max-sweep2`.
`--jobs` takes the job directories those runs measured (default: `validation/jobs` and `validation/jobs/sweep2`). The sweep2 results exist only in the third run; the
other jobs have a time in each of the first two. To score one run, give it with the sweep2 run: `fit --runs RUN_A validation/results/2026-12-13-m5max-sweep2/results.json`.
`--counters DIR` takes the counters from `run_emulator.py` output (`<job>/report.json`); without it the fit uses `metalemu.timing_calib.analytic`. The stored fit
uses `validation/data/calib-counters`, the emulator run of all 87 timing jobs with `--ops` (`validation/export_counters.py` copies a run's reports there). To evaluate constants fitted on one run against the other:
`fit --runs RUN_A --constants /tmp/c.json --write`, then `fit --runs RUN_B --constants /tmp/c.json --no-fit`.

Emulator-side workflow: `python3 validation/run_emulator.py --ops --out DIR validation/jobs/calib`, then
`python3 validation/compare.py DIR validation/jobs/calib/reference.json` for the functional check (or `compare.py DIR MAC_RESULTS_DIR` against a Mac run),
then `python3 -m metalemu.timing fit --counters DIR` or `predict DIR/<job>/report.json` for timing. A job passes `compare.py` when every checked output is within
its tolerance (`exact`, or `rtol`/`atol`). `calib/reference.json` holds the CPU-reference values of the calib jobs' outputs (the check values the jobs compare).

### sweep2

`validation/jobs/sweep2` holds eight jobs that separate what the calib and sweep data leave entangled. They ran on the M5 Max with an idle GPU
(`validation/results/2026-12-13-m5max-sweep2`, median GPU times in us):

| job | us | measures |
|---|---|---|
| `chase_l1_16kb` | 149.0 | 4096 dependent loads over 128 lines: 36.4 ns per load, the L1 |
| `chase_slc_16mb` | 407.8 | the same walk through a 16 MB buffer: 99.6 ns per load |
| `chase_dram_512mb` | 409.7 | and through a 512 MB buffer: 100.0 ns per load |
| `tiny_store` | 0.805 | a one-thread dispatch that loads nothing from a device buffer |
| `tiny_copy` | 0.994 | one load, one store, different buffers |
| `alu2_f32` | 56.75 | `alu_f32` with two dependent multiply-adds per iteration: 13.86 ns per iteration |
| `alu_ilp4_f32` | 61.47 | four independent chains: 15.01 ns per iteration |
| `matvec_reread_f32_r0256` | 199.3 | `matvec_f32_1` rereading 32 words of its row, every load an L1 hit: 48.65 ns per iteration |

The chase walks 4096 lines whatever the buffer size: a 128-byte stride over `p.k` = 4096 steps touches 4096 lines (512 KB) of the 16 MB and of the 512 MB buffer,
the same lines in every dispatch of a pass, so those two jobs measure a line held by the L2 or system-level cache and agree to 0.5%. They are not a DRAM latency; the sweep3 jobs
below cover the buffer. The set is not in the root batch; on the Mac run `metal_run --out DIR validation/jobs/sweep2`, in the emulator `run_emulator.py --out DIR validation/jobs/sweep2`.

Arithmetic behind the fitted constants (the fit uses all jobs, these are the direct readings):
- per dependent line miss, this access pattern: the 16 KB walk visits 128 lines (127 waits after the first), the 16 MB walk 4096 (4095): (407.85 - 149.00) us / (4095 - 127) = 65.2 ns. Fitted `mem_latency_us` 0.056.
- L1 hit: the 16 KB step is 36.38 ns (148.996 us / 4096) and its dependent integer ops are 3 steps; with the fitted step `latency_ns` 7.2 that leaves 14.7 ns. `matvec_reread` gives 199.27 us / 4096 = 48.65 ns per iteration, 3.5 steps (7 ops, `ilp` 2) leaving 23.3 ns. Fitted `l1_ns` 22.
- dependent step: `alu2_f32` (2 dependent multiply-adds and the loop counter per iteration) takes 13.86 ns per iteration and `alu_f32` at the same grid (`sweep_alu_f32_t14`, 2^14 threads) 13.9 ns, so the second dependent multiply-add costs nothing: the iteration is bound by the loop counter, 2 steps, 13.86 / 2 = 6.9 ns at most per step. `alu_ilp4_f32` has the shorter dependency path and is 8% slower than `alu2_f32` (1.15 ns per iteration for 2 more multiply-adds): issue rate, not latency. Fitted `latency_ns` 7.2.
- dispatch and chain: `tiny_store` 0.805 us, `tiny_copy` 0.994 us (a device load adds 0.19 us), `calib_tiny` 2.171 us (mean of its two runs), which loads what the previous dispatch stored: 2.171 - 0.994 = 1.18 us. Fitted `chain_us` 1.32, `t_dispatch_us` 0.63.

### sweep3

`validation/jobs/sweep3` holds six pointer chases for the next Mac run, with buffers of 16 KB, 1 MB, 16 MB, 128 MB, 512 MB and 2 GB, which are not used in the fit.
Each is one thread doing 2048 dependent loads per dispatch (`chase_lcg` in `sweep3/kernels.metal`). The index follows `idx = (idx * 1664525 + 1013904223 + s[idx]) & (words - 1)`
over a zero-filled buffer: a full-period LCG (multiplier 1 mod 4, odd increment), so one period visits every word once, a pseudo-random single cycle with no stride to
prefetch, and the loaded zero makes each address wait for the load before it. No fill makes a permutation (the generators are `zeros`, `constant`, `arange`, `random`, `unit`), and a stored one for 2 GB
would be 2 GB of data, so the cycle is computed. Each dispatch starts where the previous one stopped (`d[0]`), so the dispatches of a pass keep reaching lines not touched since the buffer was filled.
A run is 11 passes (2 warm-up, 9 timed) of at most 256 dispatches, so it walks at most 5.8 million words: a few laps of the 16 MB buffer and about 1% of the 2 GB one. A random walk
over a buffer larger than the cache hits the cache in proportion to its share of the buffer, so the time per step should climb from the L1 figure at 16 KB to a DRAM figure
(address translation included) as the buffer grows; the Mac run gives the curve. Time per step is the dispatch time over 2048. `run_emulator.py --out DIR validation/jobs/sweep3` runs all six clean in under 3 s.

### Fit

Held-out rule, fixed before fitting: within each family, ordered by size, positions 1, 4, 7, ... are held out (27 of the 77 calib and sweep cases; the 8 sweep2 cases are all in-sample). Held-out cases are
neighbours of fitted ones, so this tests interpolation, not unseen kernels; the leave-one-family-out table is the stricter test (target: median under 25% in every family, DESIGN.md).
The cache-transition constants (`bw_cache`, `cache_s0`, `cache_p`) are ill determined: the sweeps put the transition between 33 MB and 67 MB of traffic, the calib sizes do not.

The table below is for the stored constants, fitted on all three runs, with the measured time the mean of the runs that measured the job. The dispatch family is the single `calib_tiny` case:
2.58 us on `2026-12-12-m5max` and 1.76 us on `2026-12-13-m5max-bridge`, so the 2.17 us in the table is their mean (every other job agrees within a few percent). It is also the only case that loads
what the previous dispatch stored, so `chain_us` rests on it and the family's left-out error follows the run. Scoring each run of the root batch with the sweep2 run
(`fit --runs RUN validation/results/2026-12-13-m5max-sweep2/results.json`), the leave-one-family-out median error is under 25% in all eleven families on the bridge run (`dispatch` 24.1%, `matvec_f16` 16.9%,
`sweep_matvec` 11.9%, the rest under 9%) and in ten on the 2026-12-12 run (`dispatch` 48.2%; `triad` 15.1%, `sweep_matvec` 14.9%, `matvec_f16` 12.9%, the rest under 9%).

<!-- fit-report:begin (generated by python3 -m metalemu.timing fit --report validation/README.md) -->

Runs fitted against (directories under `validation/results/`): 2026-12-12-m5max, 2026-12-13-m5max-bridge, 2026-12-13-m5max-sweep2 (calib, sweep and sweep2 jobs, M5 Max, macOS 27.2.1). The constants are fitted on all of these runs together, and the `measured us` column is the mean of the median GPU times of the runs. 85 cases: 58 in-sample, 27 held out. The jobs without a timing case are the two `calib_fill` jobs, which only check outputs. Counters and op counts are measured by the emulator (`run_emulator.py --ops`, stored in `validation/data/calib-counters`, fitted with `--counters`); only `ilp` is hand-set (`metalemu.timing_calib.analytic`).

Hold-out rule: Within each family of cases, ordered by size (copy and triad: MB per buffer; threadgroup sweeps: threads per group; matvec: token columns; sweeps: log2 size), the cases at positions 1, 4, 7, ... (0-based) are held out; the rest are in-sample. The rule was fixed before any fit. The first case of every family is in-sample, which keeps the tiny-dispatch and 32-thread-group anchors in the fit.

```
case                         family        split     measured us  predicted us    error run spread  binding
-----------------------------------------------------------------------------------------------------------
calib_tiny                   dispatch      fit              2.17          2.17    -0.1%      37.4%  chain
calib_copy_f32_4mb           copy          fit             11.38         11.62    +2.1%       3.1%  launch
calib_copy_f32_64mb          copy          held-out       247.06        252.43    +2.2%       0.4%  dram
calib_copy_f32_256mb         copy          fit            984.29       1062.31    +7.9%       0.3%  dram
calib_triad_f32_4mb          triad         fit             19.43         17.29   -11.0%       7.5%  dram
calib_triad_f32_64mb         triad         held-out       369.51        401.34    +8.6%       0.5%  dram
calib_triad_f32_256mb        triad         fit           1805.81       1605.80   -11.1%      36.5%  dram
calib_alu_f32                alu           fit          11462.96      12002.26    +4.7%       0.4%  alu
calib_alu_f16                alu           held-out     11484.37      12012.95    +4.6%       0.5%  alu
calib_alu_u32                alu           fit          11371.84      11235.59    -1.2%       0.5%  alu
calib_tg_alu_f32_wg32        tg_alu        fit          11455.39      12002.26    +4.8%       0.8%  alu
calib_tg_alu_f32_wg128       tg_alu        held-out     11456.16      12002.26    +4.8%       0.9%  alu
calib_tg_alu_f32_wg256       tg_alu        fit          11461.68      12002.26    +4.7%       1.0%  alu
calib_tg_alu_f32_wg512       tg_alu        fit          11492.53      12002.26    +4.4%       1.1%  alu
calib_tg_alu_f32_wg1024      tg_alu        held-out     11519.53      12002.26    +4.2%       1.3%  alu
calib_tg_copy_f32_wg32       tg_copy       fit            365.18        352.50    -3.5%       2.2%  launch
calib_tg_copy_f32_wg128      tg_copy       held-out       252.86        252.43    -0.2%       6.4%  dram
calib_tg_copy_f32_wg256      tg_copy       fit            250.93        252.43    +0.6%       5.5%  dram
calib_tg_copy_f32_wg512      tg_copy       fit            250.69        252.43    +0.7%       4.1%  dram
calib_tg_copy_f32_wg1024     tg_copy       held-out       251.73        252.43    +0.3%       6.9%  dram
calib_matvec_f32_1           matvec_f32    fit            418.88        419.23    +0.1%       4.0%  dram
calib_matvec_f32_2           matvec_f32    held-out       437.57        419.33    -4.2%       4.8%  dram
calib_matvec_f32_3           matvec_f32    fit            416.82        419.44    +0.6%       5.5%  dram
calib_matvec_f32_4           matvec_f32    fit            421.03        419.56    -0.3%       2.9%  dram
calib_matvec_f32_5           matvec_f32    held-out       427.43        419.68    -1.8%       2.0%  dram
calib_matvec_f32_6           matvec_f32    fit            420.71        419.80    -0.2%       2.7%  dram
calib_matvec_f32_7           matvec_f32    fit            442.38        419.92    -5.1%       0.3%  dram
calib_matvec_f32_8           matvec_f32    held-out       443.97        420.04    -5.4%       1.1%  dram
calib_matvec_f16_1           matvec_f16    fit            241.87        262.13    +8.4%       2.1%  alu
calib_matvec_f16_2           matvec_f16    held-out       235.73        262.15   +11.2%       1.2%  alu
calib_matvec_f16_3           matvec_f16    fit            253.26        262.19    +3.5%       3.6%  alu
calib_matvec_f16_4           matvec_f16    fit            250.80        262.23    +4.6%       0.9%  alu
calib_matvec_f16_5           matvec_f16    held-out       253.93        262.29    +3.3%       0.4%  alu
calib_matvec_f16_6           matvec_f16    fit            270.01        262.33    -2.8%       2.7%  alu
calib_matvec_f16_7           matvec_f16    fit            283.21        282.99    -0.1%       0.9%  alu
calib_matvec_f16_8           matvec_f16    held-out       300.73        309.00    +2.8%       0.7%  alu
sweep_copy_f32_n10           sweep_copy    fit              0.87          0.91    +4.5%       1.3%  dispatch
sweep_copy_f32_n11           sweep_copy    held-out         0.87          0.92    +5.7%       2.1%  dispatch
sweep_copy_f32_n12           sweep_copy    fit              0.91          0.94    +3.3%       3.3%  dispatch
sweep_copy_f32_n13           sweep_copy    fit              0.95          0.97    +2.4%       0.2%  dispatch
sweep_copy_f32_n14           sweep_copy    held-out         1.05          1.05    -0.4%       1.0%  dispatch
sweep_copy_f32_n15           sweep_copy    fit              1.21          1.20    -0.6%       0.2%  dispatch
sweep_copy_f32_n16           sweep_copy    fit              1.46          1.50    +2.9%       1.3%  launch
sweep_copy_f32_n17           sweep_copy    held-out         1.82          2.11   +15.9%       0.5%  launch
sweep_copy_f32_n18           sweep_copy    fit              3.18          3.42    +7.6%       0.2%  launch
sweep_copy_f32_n19           sweep_copy    fit              5.85          6.15    +5.2%       0.9%  launch
sweep_copy_f32_n20           sweep_copy    held-out        10.96         11.62    +6.0%       0.1%  launch
sweep_copy_f32_n21           sweep_copy    fit             22.18         22.62    +2.0%       0.2%  launch
sweep_copy_f32_n22           sweep_copy    fit             44.67         44.61    -0.1%       0.1%  launch
sweep_copy_f32_n23           sweep_copy    held-out       117.97         88.69   -24.8%       1.8%  launch
sweep_copy_f32_n24           sweep_copy    fit            248.30        252.43    +1.7%       2.4%  dram
sweep_copy_f32_n25           sweep_copy    fit            509.81        531.44    +4.2%       0.3%  dram
sweep_copy_f32_n26           sweep_copy    held-out       994.51       1062.31    +6.8%       2.2%  dram
sweep_alu_f32_t05            sweep_alu     fit             54.52         30.45   -44.1%       0.4%  alu
sweep_alu_f32_t06            sweep_alu     held-out        54.64         60.12   +10.0%       0.1%  alu
sweep_alu_f32_t07            sweep_alu     fit             54.62         60.12   +10.1%       0.3%  alu
sweep_alu_f32_t08            sweep_alu     fit             54.73         60.12    +9.9%       0.2%  alu
sweep_alu_f32_t09            sweep_alu     held-out        54.49         60.12   +10.3%       0.3%  alu
sweep_alu_f32_t10            sweep_alu     fit             54.41         60.13   +10.5%       0.6%  alu
sweep_alu_f32_t11            sweep_alu     fit             54.37         60.13   +10.6%       0.7%  alu
sweep_alu_f32_t12            sweep_alu     held-out        54.25         60.14   +10.9%       0.2%  alu
sweep_alu_f32_t13            sweep_alu     fit             55.96         60.16    +7.5%       0.9%  alu
sweep_alu_f32_t14            sweep_alu     fit             57.04         60.20    +5.5%       1.6%  alu
sweep_alu_f32_t15            sweep_alu     held-out       112.45         94.45   -16.0%       0.5%  alu
sweep_alu_f32_t16            sweep_alu     fit            222.70        188.21   -15.5%       0.3%  alu
sweep_alu_f32_t17            sweep_alu     fit            392.65        375.73    -4.3%       0.3%  alu
sweep_alu_f32_t18            sweep_alu     held-out       775.19        750.78    -3.1%       0.6%  alu
sweep_alu_f32_t19            sweep_alu     fit           1488.90       1500.88    +0.8%       0.4%  alu
sweep_alu_f32_t20            sweep_alu     fit           2899.00       3001.08    +3.5%       0.6%  alu
sweep_alu_f32_t21            sweep_alu     held-out      5764.09       6001.47    +4.1%       1.0%  alu
sweep_matvec_f32_r0064       sweep_matvec  fit            196.97        189.17    -4.0%       0.4%  alu
sweep_matvec_f32_r0128       sweep_matvec  held-out       196.97        190.33    -3.4%       0.3%  alu
sweep_matvec_f32_r0256       sweep_matvec  fit            198.26        192.74    -2.8%       0.2%  alu
sweep_matvec_f32_r0512       sweep_matvec  fit            216.30        197.57    -8.7%       0.2%  alu
sweep_matvec_f32_r1024       sweep_matvec  held-out       226.65        207.23    -8.6%       2.6%  alu
sweep_matvec_f32_r2048       sweep_matvec  fit            244.41        226.55    -7.3%       1.2%  alu
sweep_matvec_f32_r4096       sweep_matvec  fit            292.73        265.68    -9.2%       1.0%  alu
sweep2_chase_l1_16kb         sweep2_chase  fit            149.00        188.04   +26.2%       0.0%  alu
sweep2_chase_slc_16mb        sweep2_chase  fit            407.85        409.34    +0.4%       0.0%  alu
sweep2_chase_dram_512mb      sweep2_chase  fit            409.75        409.34    -0.1%       0.0%  alu
sweep2_tiny_store            sweep2_dispatch fit              0.81          0.82    +1.5%       0.0%  dispatch
sweep2_tiny_copy             sweep2_dispatch fit              0.99          0.87   -12.5%       0.0%  dispatch
sweep2_alu2_f32              sweep2_alu    fit             56.75         60.15    +6.0%       0.0%  alu
sweep2_alu_ilp4_f32          sweep2_alu    fit             61.47         61.51    +0.1%       0.0%  alu
sweep2_matvec_reread_f32_r0256 sweep2_matvec fit            199.27        195.70    -1.8%       0.0%  alu
```

```
in-sample  n=58  median |error|   4.1%   mean   5.5%   max  44.1%   within 25%: 56/58   bias +0.5%
held-out   n=27  median |error|   4.8%   mean   6.6%   max  24.8%   within 25%: 27/27   bias +1.6%
all        n=85  median |error|   4.3%   mean   5.9%   max  44.1%   within 25%: 83/85   bias +0.8%
run-to-run spread of the measurement itself (the cases measured in both the 2026-12-12 and the bridge run): median 0.9%, max 37.4%
```

The largest in-sample error is `sweep_alu_f32_t05` (-44%), the outlier of the fit; it runs the smallest grid of its sweep (2^5 threads). No cause is identified.

Leave-one-family-out (fit on every other family, predict this one; the family's own constants are never seen):

```
family left out    n  median |error|  max |error|     bias  constants nothing else fixes (left neutral)
-------------------------------------------------------------------------------------------------------
dispatch           1           38.5%        38.5%   -38.5%  -
copy               3            3.0%         7.2%    +3.7%  -
triad              3           15.1%        19.1%   -10.1%  -
alu                3            5.7%         5.8%    +5.5%  c_fp16
tg_alu             5            8.1%         8.1%    +7.9%  -
tg_copy            5            3.3%        43.7%   +11.2%  tg_launch_ns
matvec_f32         8            3.3%         7.5%    -4.2%  -
matvec_f16         8           15.1%        23.8%   +12.5%  -
sweep_copy        17            8.5%        22.7%    +6.3%  -
sweep_alu         17            4.4%        47.1%    -4.3%  -
sweep_matvec       7           13.6%        17.5%   -14.1%  -
```

In the last column, a fit that leaves a family out sets the constants only that family determines (the ones listed in `NEUTRAL` in `metalemu/timing_calib.py`) to a neutral value, because no other family fixes them. The column names those that stayed at the neutral value in that fit; `-` means none did. The sweep2 families are not left out: each is the only data for the constants it measures, so predicting it from the rest would test nothing; they stay in every fit.

Naive roofline for the f32 matvec at 1 column (unique bytes / 548 GB/s, the fitted `bw_dram_gbs` in `metalemu/timing_constants.json`): 246 us predicted against 419 us measured (-41%). The model gives 419 us (+0%): each thread walks 127 cache lines of its own row and waits for each, a delay the roofline does not have and the streaming time adds to.

<!-- fit-report:end -->
