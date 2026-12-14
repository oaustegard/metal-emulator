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
(it needs a checkout of the erisinky source, see `validation/jobs/erisinky/README.md`). Results `metal-results/1` (section `results.json`). Reference `metal-reference/1`: per job, per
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

A *job set* is a directory of job files with its own `batch.json` (a list of jobs to run together).

- **calib** (`calib/`, 38 jobs) ports the 24 kernels of metal-calib: tiny, fill f32/f16, copy (4/64/256 MB), triad (3 sizes), alu f32/f16/u32, tg_alu and tg_copy at
  workgroup 32..1024, matvec f32/f16 with 1..8 columns. `reference.json` holds the CPU-reference check values of their outputs: 25 taken from metal-calib's
  cpu_reference.json, 13 closed forms. The three metal-calib Mac runs reproduce all 25 (`compare.py`).
- **sweep** (`sweep/`, 41 jobs): copy n=2^10..2^26, alu with 2^5..2^21 threads, matvec rows 64..4096. The Mac runs them to separate the dispatch cost from memory latency
  and to pin the cache transition.
- **sweep2** (`sweep2/`, 8 jobs) and **sweep3** (`sweep3/`, 6 jobs): single-term measurements for the timing model, described in the sections sweep2 and sweep3.
- **root batch**: `validation/jobs/batch.json`, which lists calib and sweep, 79 jobs. The other sets have their own batch files.
- `probes/` has two jobs whose answer only the Mac can give (`meta.mac_decides`; `probes/batch.json`): `probe_half_fma` compares scalar half `a*a+c`, half4 `av*av+cv` and `fma`, and
  `probe_half4_times_float` shows the type and precision of `half4 * float` (result size and bytes). The emulator's choices are in each job's `meta.emulator_expected`; they
  are not changed until the Mac has run them.
- `erisinky/` has 23 decode-kernel jobs of the third-party erisinky engine, generated by `tools/erisinky/run_all.py`; their references are in `tools/erisinky/cases.py`, not in `reference.json`.

The emulator runs the calib jobs except the 64 MB and 256 MB variants (34 of 38, about 2 minutes) and all 34 match the reference, including
`calib_alu_f16`, because half expressions round once per statement as Metal's fused multiply-add does (DESIGN.md, Decisions).

### Result directories

Four Mac runs (`metal_run`, built and run as in `validation/mac/README.md`, on an M5 Max, macOS 27.2.1) hold the timings the model is fitted to. Each is a directory
under `validation/results/` with a `results.json` and the output buffers. "Bridge" means the job was submitted through the native bridge runner: a program on the Mac
that picks jobs up from the GitHub repo `oaustegard/gpu-bridge-comms`, runs `metal_run` on them and returns the results.

| directory | what |
|---|---|
| `2026-12-12-m5max` | the root batch (79 jobs), run by `metal_run` directly in a Claude Code session on the Mac |
| `2026-12-13-m5max-bridge` | the root batch again, through the bridge, on an idle GPU |
| `2026-12-13-m5max-sweep2` | the 8 sweep2 jobs, through the bridge, idle GPU |
| `2026-12-13-m5max-sweep3` | the 6 sweep3 jobs, through the bridge, idle GPU |

The directories `2026-12-12-m5max-erisinky` and `2026-12-12-m5max-probes` hold the erisinky and probe jobs; the timing model does not use them.

### Job counts: 79, 77, 91, 93

79 root-batch jobs (38 calib + 41 sweep) + 8 sweep2 + 6 sweep3 = **93 jobs**. Two of them, `calib_fill_f32` and `calib_fill_f16`, only fill a buffer and have no timing case,
so the fit has **91 cases**. **77** is the same count without sweep2 and sweep3: 79 root-batch jobs minus the two fill jobs. The held-out rule applies to those 77 cases.

## Timing model (`metalemu/timing.py`)

`docs/DESIGN.md` "Timing model (WP-F)" owns the equations, the constants' meaning and the accuracy. This section covers use; the sweep2, sweep3 and Fit sections cover the data.

Terms used in these sections. *Threadgroup*: threads that share threadgroup memory and barriers; a *SIMD-group* is its 32-lane lockstep unit. *Pass*: one command buffer of
`inner` dispatches of one kernel (`inner` is set as in Timing semantics); the model predicts the GPU time of one of them. *`checked` build*: the emulator build with the detectors on, which supplies
the line counters; *`fast`* is the build without them. *Op counts*: ALU instructions per thread by kind (fp32, fp16, int, ...), measured by an emulator build with `ops=True`.
*`lower_bound`*: a prediction is `True` when a counter was missing and the figure is a minimum. *`assumptions`*: the list of strings saying which term was left out and why.
*`p.k`*: field `k` of the parameter block `P` that buffer 0 holds in the sweep2 and sweep3 jobs, the loop count of the kernel.

Predict: `python3 -m metalemu.timing predict REPORT.json` takes the `<job>/report.json` that `run_emulator.py` writes (`--ops OPS.json` supplies op counts kept
in a separate file); `python3 -m metalemu.timing predict --job JOB.json [--measured RESULTS.json]` instead runs the job in the emulator (lines and ops counters on) and
predicts, printing the measured time from a Mac results file next to it if given. `python3 -m metalemu.cli predict JOB` is the same as `--job`. DESIGN.md has a worked example.
A missing counter gives `None` for that term and `lower_bound = True`, never zero. Constants with status `prior` in `timing_constants.json` (`c_fp16`, `c_trans`,
`tg_bw_gbs`, `barrier_latency_ns`, `tg_concurrency`, `collective_latency_ns`, `simd_concurrency`, `atomic_ns`) appear in `prior_terms` and are dropped with `--no-priors`. The other
constants are fitted; the names used in the equations map to the keys of the file in the constants table of DESIGN.md.

Op-count convention (`metalemu.timing_calib.analytic` is the hand-derived cross-check and supplies `ilp` and `lilp`): ALU instructions per thread; loop counters and
address arithmetic count as `int`; loads, stores and branches count for nothing (loads are counted apart, as `loads`); `ilp` is the instructions per iteration over the
iteration's critical path (the number of independent chains for a loop with one chain), `lilp` the loads a thread has in flight together (default `ilp`). The rate constants are tied to this convention.

Fit: `python3 -m metalemu.timing fit` fits the constants.
- `--runs` takes Mac result files, each the `results.json` that `metal_run` wrote (default: the four runs of Result directories).
- `--jobs` takes the job directories those runs measured (default: `validation/jobs`, `validation/jobs/sweep2` and `validation/jobs/sweep3`). A job measured in several runs gets the mean of their times.
  The sweep2 and sweep3 jobs exist in only one run each. To score one root-batch run, give it with the sweep2 run: `fit --runs RUN_A validation/results/2026-12-13-m5max-sweep2/results.json`.
- `--counters DIR` takes the counters from `run_emulator.py` output (`<job>/report.json`); without it the fit uses `metalemu.timing_calib.analytic`. The stored fit
  uses `validation/data/calib-counters`, the emulator run of all 93 jobs with `--ops`; `validation/export_counters.py` copies a run's reports there.
- `--write` stores the constants; `--report README` rewrites the generated block of Fit. To evaluate constants fitted on one run against another:
  `fit --runs RUN_A --constants /tmp/c.json --write`, then `fit --runs RUN_B --constants /tmp/c.json --no-fit`.

Emulator-side workflow: `python3 validation/run_emulator.py --ops --out DIR validation/jobs/calib`, then
`python3 validation/compare.py DIR validation/jobs/calib/reference.json` for the functional check (or `compare.py DIR MAC_RESULTS_DIR` against a Mac run),
then `python3 -m metalemu.timing fit --counters DIR` or `predict DIR/<job>/report.json` for timing. A job passes `compare.py` when every checked output is within
its tolerance (`exact`, or `rtol`/`atol`).

### sweep2

`validation/jobs/sweep2` holds eight jobs that each isolate one term the calib and sweep data leave entangled. Run them on the Mac with `metal_run --out DIR validation/jobs/sweep2`, in the
emulator with `run_emulator.py --out DIR validation/jobs/sweep2`. Result directory `2026-12-13-m5max-sweep2`, median GPU time per dispatch:

| job | us | measures |
|---|---|---|
| `chase_l1_16kb` | 149.0 | 4096 dependent loads over 128 lines: 36.4 ns per load, the L1 |
| `chase_slc_16mb` | 407.8 | the same walk through a 16 MB buffer: 99.6 ns per load |
| `chase_dram_512mb` | 409.7 | the same walk through a 512 MB buffer: 100.0 ns per load |
| `tiny_store` | 0.805 | a one-thread dispatch that loads nothing from a device buffer |
| `tiny_copy` | 0.994 | one load, one store, different buffers |
| `alu2_f32` | 56.75 | `alu_f32` with two dependent multiply-adds per iteration: 13.86 ns per iteration |
| `alu_ilp4_f32` | 61.47 | four independent chains: 15.01 ns per iteration |
| `matvec_reread_f32_r0256` | 199.3 | `matvec_f32_1` rereading 32 words of its row, every load an L1 hit: 48.65 ns per iteration |

The chase kernel takes `p.k` = 4096 steps of 128 bytes (32 words) each, so it touches 4096 lines (512 KB) of a 16 MB and of a 512 MB buffer alike, the same lines in every dispatch of a pass.
Both measure a line held by the L2 or system-level cache and agree to 0.5%. The job `chase_dram_512mb` keeps its name, but it does not reach DRAM; `sweep3` does.

Arithmetic behind the fitted constants (the fit uses all jobs; these are direct readings):
- per dependent line miss, this access pattern: the 16 KB walk visits 128 lines (127 waits after the first), the 16 MB walk 4096 (4095): (407.85 - 149.00) us / (4095 - 127) = 65.2 ns. This is the `miss_latency` of a 512 KB span (about 60 ns in the fit).
- L1 hit: the 16 KB step is 36.38 ns (148.996 us / 4096) and its dependent integer ops are 3 steps; with the fitted step `latency_ns` 7.2 that leaves 14.7 ns. `matvec_reread` gives 199.27 us / 4096 = 48.65 ns per iteration, 3.5 steps (7 ops, `ilp` 2) leaving 23.3 ns. Fitted `l1_ns` 18.
- dependent step: `alu2_f32` (2 dependent multiply-adds and the loop counter per iteration) takes 13.86 ns per iteration and `alu_f32` at the same grid (`sweep_alu_f32_t14`, 2^14 threads) 13.9 ns, so the second dependent multiply-add costs nothing: the iteration is bound by the loop counter, 2 steps, 13.86 / 2 = 6.9 ns at most per step. `alu_ilp4_f32` has the shorter dependency path and is 8% slower than `alu2_f32` (1.15 ns per iteration for 2 more multiply-adds): issue rate, not latency. Fitted `latency_ns` 7.2.
- dispatch and chain: `tiny_store` 0.805 us, `tiny_copy` 0.994 us (a device load adds 0.19 us), `calib_tiny` 2.171 us (mean of its two runs), which loads what the previous dispatch stored: 2.171 - 0.994 = 1.18 us. Fitted `chain_us` 1.32, `t_dispatch_us` 0.71.

### sweep3

`validation/jobs/sweep3` holds six pointer chases with buffers of 16 KB, 1 MB, 16 MB, 128 MB, 512 MB and 2 GB, so the walk covers the whole buffer and the time per load is the latency of the memory level that holds it.
Result directory `2026-12-13-m5max-sweep3`; the final index of each chase equals the emulator's. Each job is one thread doing 2048 dependent loads per dispatch
(kernel `chase_lcg` in `sweep3/kernels.metal`). The index follows `idx = (idx * 1664525 + 1013904223 + s[idx]) & (words - 1)`
over a zero-filled buffer `s`: a full-period LCG (multiplier 1 mod 4, odd increment), so one period visits every word once, a pseudo-random single cycle with no stride to
prefetch, and the loaded zero makes each address wait for the load before it. No buffer fill makes a permutation (the generators are `zeros`, `constant`, `arange`, `random`, `unit`), and a stored one for 2 GB
would be 2 GB of data, so the cycle is computed. `d[0]`, the first word of the output buffer, holds the index where a dispatch stopped and the next dispatch starts from it, so the dispatches of a pass keep
reaching lines not touched since the buffer was filled. A run is 11 passes (2 warm-up, 9 timed) of at most 256 dispatches. Time per load is the dispatch time over 2048:

| buffer | ns per load | level |
|---|---|---|
| 16 KB | 47.4 | L1 |
| 1 MB | 133.2 | L2 |
| 16 MB | 346.9 | system-level cache |
| 128 MB | 449.9 | DRAM |
| 512 MB | 671.3 | DRAM and page walks |
| 2 GB | 719.2 | DRAM and page walks |

A dispatch of 2048 loads touches at most 2048 lines whatever the buffer, so the model takes the buffer's footprint from the counter `span_lines_read`, the address span of the lines read
(DESIGN.md "Report schema"), which is the whole buffer for a random walk. The model charges each line wait `miss_latency(span)` (DESIGN.md "Timing model (WP-F)"); the sweep3 rows of the table in Fit show it predicts all six chases.
`run_emulator.py --out DIR validation/jobs/sweep3` runs all six in under 3 s.

Why the 16 KB chase takes 47.4 ns per load here and 36.4 ns in sweep2: both walk 128 lines that stay in the L1, so neither reaches another memory level. The jobs differ in three ways. The `sweep2` step is
`idx = (idx + s[idx] + 32) & mask`, three dependent integer ops; the `sweep3` step has a multiply as well, four. The `sweep3` kernel starts each dispatch by loading `d[0]`, which the previous dispatch stored,
a read-after-write that costs `chain_us` (1.3 us) per dispatch. And a `sweep3` dispatch has 2048 loads where a `sweep2` dispatch has 4096, so the fixed per-dispatch cost (0.7 us and 1.3 us here, 0.7 us there) is
spread over half as many: about 1.0 ns per load against 0.2 ns. That accounts for 0.8 ns of the 11 ns; the rest is consistent with the extra multiply (a dependent step is 7.2 ns), but no job measures the multiply alone.

### Fit

The generated block at the end of this section (between the `fit-report` markers, written by `python3 -m metalemu.timing fit --report validation/README.md`) holds the hold-out rule, the per-case table,
the leave-one-family-out table and the 2 GB hold-out. Held-out cases are neighbours of fitted ones, so that rule tests interpolation, not unseen kernels; leave-one-family-out is the stricter test.
The cache-transition constants (`bw_cache`, `cache_s0`, `cache_p`) are ill determined: the calib sizes do not fix them and the `sweep_copy` sizes only bracket the transition (the held-out `sweep_copy_f32_n23`, 2^23 elements, is the worst held-out error, -23.7%).

Which fit each number comes from:

| number | fit | training set |
|---|---|---|
| per-case table and its summary (median 4.0% over 91 cases, held-out 4.5%) | the stored constants, `timing_constants.json` | all four runs; the 64 in-sample cases; measured time is the mean of the runs that measured the job |
| generated leave-one-family-out table (`dispatch` 45.5%) | one refit per family | all four runs, every family but the one left out |
| `dispatch` 23.6% | one refit per family | the bridge run with the sweep2 run |
| `dispatch` 47.8% | one refit per family | the 2026-12-12 run with the sweep2 run |
| `dispatch` 33.3% | one refit per family | the bridge run with the sweep2 and sweep3 runs |

The sweep2 and sweep3 families are never left out, because each is the only data for the constants it measures. The median error per family left out, for the four training sets
(the first three columns are run with `fit --runs ...` as in Timing model; the fourth is the generated table):

| family left out | bridge + sweep2 | 2026-12-12 + sweep2 | bridge + sweep2 + sweep3 | all four runs |
|---|---|---|---|---|
| dispatch | 23.6% | 47.8% | 33.3% | 45.5% |
| copy | 1.4% | 1.0% | 1.2% | 0.7% |
| triad | 2.9% | 11.8% | 3.3% | 15.9% |
| alu | 5.7% | 5.7% | 5.6% | 5.8% |
| tg_alu | 8.3% | 7.8% | 8.4% | 8.2% |
| tg_copy | 0.6% | 22.0% | 2.2% | 7.9% |
| matvec_f32 | 9.4% | 7.4% | 1.9% | 2.6% |
| matvec_f16 | 13.4% | 9.2% | 15.3% | 12.0% |
| sweep_copy | 7.4% | 8.4% | 7.5% | 7.4% |
| sweep_alu | 5.7% | 5.3% | 4.7% | 4.5% |
| sweep_matvec | 18.9% | 18.8% | 6.9% | 7.9% |

The target (DESIGN.md) is a median under 25% in every family. It holds for the bridge + sweep2 fit, all eleven families (22.0% for `tg_copy` on the 2026-12-12 fit is also under 25%). `dispatch` is the one
family over 25% in the other three fits, and no other family's median is. Single cases can be worse than their family's median (the `max |error|` column of the generated table:
`sweep_alu` 47.0%, `tg_copy` 43.7%, `alu` 32.6%).

Why `dispatch` moves with the training set: it is the single case `calib_tiny`, which measured 2.58 us on `2026-12-12-m5max` and 1.76 us on `2026-12-13-m5max-bridge` (the median difference between the two runs over all cases is 0.9%; the only other case more than 10% apart is `calib_triad_f32_256mb`, 36.5%, one of the three `triad` cases),
so the 2.17 us in the table is their mean. It is also the only case that loads what the previous dispatch stored, so `chain_us` rests on it, and leaving it out leaves `chain_us` at its starting value.
The left-out error therefore depends on which measurement is the target and on whether sweep3 is in the training set: 23.6% against the bridge value, 47.8% against the 2026-12-12 value, 45.5% against the mean of the two.
A second read-after-write job would fix this (DESIGN.md "Timing model (WP-F)", Accuracy).

<!-- fit-report:begin (generated by python3 -m metalemu.timing fit --report validation/README.md) -->

Runs fitted against (directories under `validation/results/`): 2026-12-12-m5max, 2026-12-13-m5max-bridge, 2026-12-13-m5max-sweep2, 2026-12-13-m5max-sweep3 (calib, sweep, sweep2 and sweep3 jobs, M5 Max, macOS 27.2.1). The constants are fitted on all of these runs together, and the `measured us` column is the mean of the median GPU times of the runs. 91 cases: 64 in-sample, 27 held out (the two `calib_fill` jobs only check outputs and have no timing case). `error` is predicted over measured minus 1; `run spread` is (max - min) / mean of a case's times over the runs that measured it (0 for a case measured once); `binding` is the model's largest term. Counters and op counts are measured by the emulator (`run_emulator.py --ops`, stored in `validation/data/calib-counters`, fitted with `--counters`); only `ilp` is hand-set (`metalemu.timing_calib.analytic`).

Hold-out rule: Within each family of cases, ordered by size (copy and triad: MB per buffer; threadgroup sweeps: threads per group; matvec: token columns; sweeps: log2 size), the cases at positions 1, 4, 7, ... (0-based) are held out; the rest are in-sample. The rule was fixed before any fit. The first case of every family is in-sample, which keeps the tiny-dispatch and 32-thread-group anchors in the fit.

Per case, for the stored constants (the fit on all of the runs named at the start of this block):

```
case                         family        split     measured us  predicted us    error run spread  binding
-----------------------------------------------------------------------------------------------------------
calib_tiny                   dispatch      fit              2.17          2.17    -0.1%      37.4%  chain
calib_copy_f32_4mb           copy          fit             11.38         11.61    +2.0%       3.1%  launch
calib_copy_f32_64mb          copy          held-out       247.06        243.47    -1.5%       0.4%  dram
calib_copy_f32_256mb         copy          fit            984.29       1063.21    +8.0%       0.3%  dram
calib_triad_f32_4mb          triad         fit             19.43         17.23   -11.3%       7.5%  dram
calib_triad_f32_64mb         triad         held-out       369.51        398.02    +7.7%       0.5%  dram
calib_triad_f32_256mb        triad         fit           1805.81       1606.39   -11.0%      36.5%  dram
calib_alu_f32                alu           fit          11462.96      11995.56    +4.6%       0.4%  alu
calib_alu_f16                alu           held-out     11484.37      12005.92    +4.5%       0.5%  alu
calib_alu_u32                alu           fit          11371.84      11381.36    +0.1%       0.5%  alu
calib_tg_alu_f32_wg32        tg_alu        fit          11455.39      11995.56    +4.7%       0.8%  alu
calib_tg_alu_f32_wg128       tg_alu        held-out     11456.16      11995.56    +4.7%       0.9%  alu
calib_tg_alu_f32_wg256       tg_alu        fit          11461.68      11995.56    +4.7%       1.0%  alu
calib_tg_alu_f32_wg512       tg_alu        fit          11492.53      11995.56    +4.4%       1.1%  alu
calib_tg_alu_f32_wg1024      tg_alu        held-out     11519.53      11995.56    +4.1%       1.3%  alu
calib_tg_copy_f32_wg32       tg_copy       fit            365.18        349.73    -4.2%       2.2%  launch
calib_tg_copy_f32_wg128      tg_copy       held-out       252.86        243.47    -3.7%       6.4%  dram
calib_tg_copy_f32_wg256      tg_copy       fit            250.93        243.47    -3.0%       5.5%  dram
calib_tg_copy_f32_wg512      tg_copy       fit            250.69        243.47    -2.9%       4.1%  dram
calib_tg_copy_f32_wg1024     tg_copy       held-out       251.73        243.47    -3.3%       6.9%  dram
calib_matvec_f32_1           matvec_f32    fit            418.88        435.44    +4.0%       4.0%  dram
calib_matvec_f32_2           matvec_f32    held-out       437.57        435.53    -0.5%       4.8%  dram
calib_matvec_f32_3           matvec_f32    fit            416.82        435.64    +4.5%       5.5%  dram
calib_matvec_f32_4           matvec_f32    fit            421.03        435.76    +3.5%       2.9%  dram
calib_matvec_f32_5           matvec_f32    held-out       427.43        435.87    +2.0%       2.0%  dram
calib_matvec_f32_6           matvec_f32    fit            420.71        435.99    +3.6%       2.7%  dram
calib_matvec_f32_7           matvec_f32    fit            442.38        436.11    -1.4%       0.3%  dram
calib_matvec_f32_8           matvec_f32    held-out       443.97        436.23    -1.7%       1.1%  dram
calib_matvec_f16_1           matvec_f16    fit            241.87        261.93    +8.3%       2.1%  alu
calib_matvec_f16_2           matvec_f16    held-out       235.73        261.96   +11.1%       1.2%  alu
calib_matvec_f16_3           matvec_f16    fit            253.26        262.01    +3.5%       3.6%  alu
calib_matvec_f16_4           matvec_f16    fit            250.80        262.06    +4.5%       0.9%  alu
calib_matvec_f16_5           matvec_f16    held-out       253.93        262.12    +3.2%       0.4%  alu
calib_matvec_f16_6           matvec_f16    fit            270.01        262.17    -2.9%       2.7%  alu
calib_matvec_f16_7           matvec_f16    fit            283.21        282.48    -0.3%       0.9%  alu
calib_matvec_f16_8           matvec_f16    held-out       300.73        308.27    +2.5%       0.7%  alu
sweep_copy_f32_n10           sweep_copy    fit              0.87          0.90    +4.1%       1.3%  dispatch
sweep_copy_f32_n11           sweep_copy    held-out         0.87          0.91    +5.3%       2.1%  dispatch
sweep_copy_f32_n12           sweep_copy    fit              0.91          0.93    +3.0%       3.3%  dispatch
sweep_copy_f32_n13           sweep_copy    fit              0.95          0.97    +2.0%       0.2%  dispatch
sweep_copy_f32_n14           sweep_copy    held-out         1.05          1.04    -0.8%       1.0%  dispatch
sweep_copy_f32_n15           sweep_copy    fit              1.21          1.19    -1.1%       0.2%  dispatch
sweep_copy_f32_n16           sweep_copy    fit              1.46          1.49    +2.4%       1.3%  dispatch
sweep_copy_f32_n17           sweep_copy    held-out         1.82          2.09   +15.2%       0.5%  launch
sweep_copy_f32_n18           sweep_copy    fit              3.18          3.44    +8.2%       0.2%  launch
sweep_copy_f32_n19           sweep_copy    fit              5.85          6.16    +5.3%       0.9%  launch
sweep_copy_f32_n20           sweep_copy    held-out        10.96         11.61    +5.9%       0.1%  launch
sweep_copy_f32_n21           sweep_copy    fit             22.18         22.52    +1.5%       0.2%  launch
sweep_copy_f32_n22           sweep_copy    fit             44.67         44.33    -0.8%       0.1%  launch
sweep_copy_f32_n23           sweep_copy    held-out       117.97         90.05   -23.7%       1.8%  launch
sweep_copy_f32_n24           sweep_copy    fit            248.30        243.47    -1.9%       2.4%  dram
sweep_copy_f32_n25           sweep_copy    fit            509.81        530.94    +4.1%       0.3%  dram
sweep_copy_f32_n26           sweep_copy    held-out       994.51       1063.21    +6.9%       2.2%  dram
sweep_alu_f32_t05            sweep_alu     fit             54.52         30.49   -44.1%       0.4%  alu
sweep_alu_f32_t06            sweep_alu     held-out        54.64         60.18   +10.1%       0.1%  alu
sweep_alu_f32_t07            sweep_alu     fit             54.62         60.18   +10.2%       0.3%  alu
sweep_alu_f32_t08            sweep_alu     fit             54.73         60.18   +10.0%       0.2%  alu
sweep_alu_f32_t09            sweep_alu     held-out        54.49         60.18   +10.4%       0.3%  alu
sweep_alu_f32_t10            sweep_alu     fit             54.41         60.18   +10.6%       0.6%  alu
sweep_alu_f32_t11            sweep_alu     fit             54.37         60.19   +10.7%       0.7%  alu
sweep_alu_f32_t12            sweep_alu     held-out        54.25         60.19   +11.0%       0.2%  alu
sweep_alu_f32_t13            sweep_alu     fit             55.96         60.21    +7.6%       0.9%  alu
sweep_alu_f32_t14            sweep_alu     fit             57.04         60.25    +5.6%       1.6%  alu
sweep_alu_f32_t15            sweep_alu     held-out       112.45         94.43   -16.0%       0.5%  alu
sweep_alu_f32_t16            sweep_alu     fit            222.70        188.13   -15.5%       0.3%  alu
sweep_alu_f32_t17            sweep_alu     fit            392.65        375.55    -4.4%       0.3%  alu
sweep_alu_f32_t18            sweep_alu     held-out       775.19        750.39    -3.2%       0.6%  alu
sweep_alu_f32_t19            sweep_alu     fit           1488.90       1500.07    +0.7%       0.4%  alu
sweep_alu_f32_t20            sweep_alu     fit           2899.00       2999.43    +3.5%       0.6%  alu
sweep_alu_f32_t21            sweep_alu     held-out      5764.09       5998.14    +4.1%       1.0%  alu
sweep_matvec_f32_r0064       sweep_matvec  fit            196.97        177.11   -10.1%       0.4%  alu
sweep_matvec_f32_r0128       sweep_matvec  held-out       196.97        181.18    -8.0%       0.3%  alu
sweep_matvec_f32_r0256       sweep_matvec  fit            198.26        197.32    -0.5%       0.2%  alu
sweep_matvec_f32_r0512       sweep_matvec  fit            216.30        210.60    -2.6%       0.2%  alu
sweep_matvec_f32_r1024       sweep_matvec  held-out       226.65        221.03    -2.5%       2.6%  alu
sweep_matvec_f32_r2048       sweep_matvec  fit            244.41        240.34    -1.7%       1.2%  alu
sweep_matvec_f32_r4096       sweep_matvec  fit            292.73        281.81    -3.7%       1.0%  alu
sweep2_chase_l1_16kb         sweep2_chase  fit            149.00        164.71   +10.6%       0.0%  alu
sweep2_chase_slc_16mb        sweep2_chase  fit            407.85        408.63    +0.2%       0.0%  alu
sweep2_chase_dram_512mb      sweep2_chase  fit            409.75        408.63    -0.3%       0.0%  alu
sweep2_tiny_store            sweep2_dispatch fit              0.81          0.83    +2.7%       0.0%  dispatch
sweep2_tiny_copy             sweep2_dispatch fit              0.99          0.87   -12.4%       0.0%  dispatch
sweep2_alu2_f32              sweep2_alu    fit             56.75         60.22    +6.1%       0.0%  alu
sweep2_alu_ilp4_f32          sweep2_alu    fit             61.47         61.60    +0.2%       0.0%  alu
sweep2_matvec_reread_f32_r0256 sweep2_matvec fit            199.27        178.24   -10.6%       0.0%  alu
sweep3_chase_16kb            sweep3_chase  fit             97.03         99.59    +2.6%       0.0%  alu
sweep3_chase_1mb             sweep3_chase  fit            272.71        276.26    +1.3%       0.0%  alu
sweep3_chase_16mb            sweep3_chase  fit            710.52        713.72    +0.4%       0.0%  alu
sweep3_chase_128mb           sweep3_chase  fit            921.37        903.63    -1.9%       0.0%  alu
sweep3_chase_512mb           sweep3_chase  fit           1374.88       1419.75    +3.3%       0.0%  alu
sweep3_chase_2gb             sweep3_chase  fit           1472.94       1427.47    -3.1%       0.0%  alu
```

Summary of that table:

```
in-sample  n=64  median |error|   3.6%   mean   5.1%   max  44.1%   within 25%: 63/64   bias +0.4%
held-out   n=27  median |error|   4.5%   mean   6.4%   max  23.7%   within 25%: 27/27   bias +1.6%
all        n=91  median |error|   4.0%   mean   5.5%   max  44.1%   within 25%: 90/91   bias +0.8%
run-to-run spread of the measurement itself (the cases measured in both the 2026-12-12 and the bridge run): median 0.9%, max 37.4%
```

The largest in-sample error is `sweep_alu_f32_t05` (-44%), the outlier of the fit; it runs the smallest grid of its sweep (2^5 threads). No cause is identified.

Leave-one-family-out. Training set of every row: all of the runs named at the start of this block, every family but the one left out (its in-sample and held-out cases alike); the left-out family's own constants are never seen. This is not the stored fit, and `validation/README.md` "Fit" gives the same test on other training sets:

```
family left out    n  median |error|  max |error|     bias  constants nothing else fixes (left neutral)
-------------------------------------------------------------------------------------------------------
dispatch           1           45.5%        45.5%   -45.5%  -
copy               3            0.7%         8.6%    +2.7%  -
triad              3           15.9%        17.0%   -10.1%  -
alu                3            5.8%        32.6%   +14.7%  c_fp16
tg_alu             5            8.2%         8.2%    +8.0%  -
tg_copy            5            7.9%        43.7%    +2.4%  tg_launch_ns
matvec_f32         8            2.6%         4.4%    +1.6%  -
matvec_f16         8           12.0%        20.4%    +9.4%  -
sweep_copy        17            7.4%        22.7%    +5.7%  -
sweep_alu         17            4.5%        47.0%    -4.2%  -
sweep_matvec       7            7.9%        17.6%    -8.6%  -
```

In the last column, a fit that leaves a family out sets the constants only that family determines (the ones listed in `NEUTRAL` in `metalemu/timing_calib.py`) to a neutral value, because no other family fixes them. The column names those that stayed at the neutral value in that fit; `-` means none did. The sweep2 and sweep3 families are not left out: each is the only data for the constants it measures, so predicting it from the rest would test nothing; they stay in every fit.

Held-out job: sweep3_chase_2gb predicted from a fit on every other case (it never saw this one): 1381.3 us against 1472.9 us measured (-6.2%) (that fit: dram_latency 304 ns, tlb_latency 323 ns, tlb_reach 162 MB).

Naive roofline for the f32 matvec at 1 column (unique bytes / 548 GB/s, the fitted `bw_dram_gbs` in `metalemu/timing_constants.json`): 246 us predicted against 419 us measured (-41%). The model gives 435 us (+4%): each thread walks 127 cache lines of its own row and waits for each, a delay the roofline does not have and the streaming time adds to.

<!-- fit-report:end -->
