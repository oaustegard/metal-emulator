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
    validation/jobs/              job sets: calib/ (38 jobs + kernels.metal + reference.json), sweep/ (41), sweep2/ (8), sweep3/ (6),
                                  sweep4/ (20), sweep5/ (17), erisinky/ (23), probes/ (2)
    validation/mac/               metal_run.swift, README (what the M5 session runs), check.sh, stub/
    validation/run_emulator.py    runs jobs in the emulator, writes the Mac's output layout plus report.json
    validation/compare.py         per-job comparison, exit status nonzero on mismatch
    validation/data/metal-calib/  copies of the results of metal-calib (directory `metal-calib` of oaustegard/experiments,
                                  commit d258bc2): its CPU reference values and its first Mac timings
    validation/data/calib-counters/  the emulator's counters of every timed job, which the stored fit reads
    validation/results/           the Mac runs the model is fitted to (Result directories)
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
- **sweep4** (`sweep4/`, 20 jobs) and **sweep5** (`sweep5/`, 17 jobs): dispatches that load what the previous dispatch stored, and loops of dependent steps at several
  chain lengths and grid sizes, described in the sections sweep4 and sweep5.
- **root batch**: `validation/jobs/batch.json`, which lists calib and sweep, 79 jobs. The other sets have their own batch files.
- `probes/` has two jobs whose answer only the Mac can give (`meta.mac_decides`; `probes/batch.json`): `probe_half_fma` compares scalar half `a*a+c`, half4 `av*av+cv` and `fma`, and
  `probe_half4_times_float` shows the type and precision of `half4 * float` (result size and bytes). The emulator's choices are in each job's `meta.emulator_expected`; they
  are not changed until the Mac has run them.
- `erisinky/` has 23 decode-kernel jobs of the third-party erisinky engine, generated by `tools/erisinky/run_all.py`; their references are in `tools/erisinky/cases.py`, not in `reference.json`.

The emulator runs the calib jobs except the 64 MB and 256 MB variants (34 of 38, about 2 minutes) and all 34 match the reference, including
`calib_alu_f16`, because half expressions round once per statement as Metal's fused multiply-add does (DESIGN.md, Decisions).

### Result directories

Eleven Mac runs (`metal_run`, built and run as in `validation/mac/README.md`, on an M5 Max, macOS 27.2.1) hold the timings the model is fitted to. Each is a directory
under `validation/results/` with a `results.json` and the output buffers. "Bridge" means the job was submitted through the native bridge runner: a program on the Mac
that picks jobs up from the GitHub repo `oaustegard/gpu-bridge-comms`, runs `metal_run` on them and returns the results.

| directory | what |
|---|---|
| `2026-12-12-m5max` | the root batch (79 jobs), run by `metal_run` directly in a Claude Code session on the Mac |
| `2026-12-13-m5max-bridge` | the root batch again, through the bridge, on an idle GPU |
| `2026-12-13-m5max-sweep2` | the 8 sweep2 jobs, through the bridge, idle GPU |
| `2026-12-13-m5max-sweep3` | the 6 sweep3 jobs, through the bridge, idle GPU |
| `2026-12-15-m5max-sweep4-run1`, `-run2`, `-run3` | the 20 sweep4 jobs three times, through the bridge; their first eight jobs ran on a GPU coming out of idle (sweep4) |
| `2026-12-15-m5max-sweep4-warm1`, `-warm2` | the eight sweep4 dispatch jobs after two heavy ones (`sweep4_dep8_f32_t14`, `sweep4_dep8_f32_t18`), through the bridge |
| `2026-12-15-m5max-sweep5-run1`, `-run2` | the 17 sweep5 jobs twice, through the bridge |

The directories `2026-12-12-m5max-erisinky` and `2026-12-12-m5max-probes` hold the erisinky and probe jobs; the timing model does not use them.

### Job counts

79 root-batch jobs (38 calib + 41 sweep) + 8 sweep2 + 6 sweep3 + 20 sweep4 + 17 sweep5 = **130 jobs**. Four are not timing cases: `calib_fill_f32` and
`calib_fill_f16` only fill a buffer, `sweep5_warm` only warms the GPU, and `calib_tiny` was measured only on a GPU coming out of idle (sweep4). The fit has **126 cases**.

## Timing model (`metalemu/timing.py`)

`docs/DESIGN.md` "Timing model (WP-F)" owns the equations, the constants' meaning and the accuracy. This section covers use; the sweep2 to sweep5 and Fit sections cover the data.

Terms used in these sections. *Threadgroup*: threads that share threadgroup memory and barriers; a *SIMD-group* is its 32-lane lockstep unit. *Pass*: one command buffer of
`inner` dispatches of one kernel (`inner` is set as in Timing semantics); the model predicts the GPU time of one of them. *`checked` build*: the emulator build with the detectors on, which supplies
the line counters; *`fast`* is the build without them. *Op counts*: ALU instructions per thread by kind (fp32, fp16, int, ...), measured by an emulator build with `ops=True`.
*`lower_bound`*: a prediction is `True` when a counter was missing and the figure is a minimum. *`assumptions`*: the list of strings saying which term was left out and why.
*`p.k`*: field `k` of the parameter block `P` that buffer 0 holds in the sweep2 to sweep5 jobs, the loop count of the kernel.

Predict: `python3 -m metalemu.timing predict REPORT.json` takes the `<job>/report.json` that `run_emulator.py` writes (`--ops OPS.json` supplies op counts kept
in a separate file); `python3 -m metalemu.timing predict --job JOB.json [--measured RESULTS.json]` instead runs the job in the emulator (lines and ops counters on) and
predicts, printing the measured time from a Mac results file next to it if given. `python3 -m metalemu.cli predict JOB` is the same as `--job`. DESIGN.md has a worked example.
A missing counter gives `None` for that term and `lower_bound = True`, never zero. Constants with status `prior` in `timing_constants.json` (`c_fp16`, `c_trans`,
`tg_bw_gbs`, `barrier_latency_ns`, `tg_concurrency`, `collective_latency_ns`, `simd_concurrency`, `atomic_ns`) appear in `prior_terms` and are dropped with `--no-priors`. The other
constants are fitted; the names used in the equations map to the keys of the file in the constants table of DESIGN.md.

Op-count convention (`metalemu.timing_calib.analytic` is the hand-derived cross-check of the counters of the calib, sweep and sweep2 kernels; `metalemu.timing_calib.HAND`
supplies `ilp` and `lilp` for every kernel): ALU instructions per thread; loop counters and address arithmetic count as `int`; loads and stores are not arithmetic and are
counted apart (`loads`, `stores`); `branches` counts the conditional branches executed, one per loop iteration plus the tests around the loop. `ilp` is the ALU instructions of
one loop iteration, loop counter and compare included, over the dependent path of the iteration's data, loop control excluded: `dep8_f32` (sweep4) has 8 multiply-adds and 2
loop-control ops per iteration on a path of 8, so `ilp` = 10 / 8 = 1.25. `lilp` is the loads a thread has in flight together (default `ilp`). The rate constants are tied to this convention.

Fit: `python3 -m metalemu.timing fit` fits the constants.
- `--runs` takes Mac result files, each the `results.json` that `metal_run` wrote (default: the eleven runs of Result directories). Measurements listed in `COLD`
  (`metalemu/timing_calib.py`) are skipped: see Fit, cold start.
- `--jobs` takes the job directories those runs measured (default: `validation/jobs` and `validation/jobs/sweep2` to `sweep5`). A job measured in several runs gets the mean of their times.
  The sweep2 to sweep5 jobs exist only in their own runs. To score one root-batch run, give it with the sweep2 run: `fit --runs RUN_A validation/results/2026-12-13-m5max-sweep2/results.json`.
- `--counters DIR` takes the counters from `run_emulator.py` output (`<job>/report.json`); without it the fit uses `metalemu.timing_calib.analytic`. The stored fit
  uses `validation/data/calib-counters`, the emulator run of all 130 jobs with `--ops`; `validation/export_counters.py` copies a run's reports there.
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
- per dependent line miss, this access pattern: the 16 KB walk visits 128 lines (127 waits after the first), the 16 MB walk 4096 (4095): (407.85 - 149.00) us / (4095 - 127) = 65.2 ns. This is the `miss_latency` of a 512 KB span (60 ns in the fit).
- L1 hit: the 16 KB step is 36.38 ns (148.996 us / 4096) and `matvec_reread` 48.65 ns per iteration (199.27 us / 4096), each a loop of a few dependent integer ops around one L1 hit. The model gives both the same 40 ns: the loop floor `t_iter` (13.1 ns), which a path of 1 to 3 steps does not exceed, plus one `l1` (26.8 ns). The fit splits the difference, +15% and -17%; no constant of the model separates the two.
- loop iteration: `alu2_f32` (2 dependent multiply-adds per iteration) takes 13.86 ns per iteration and `alu_f32` at the same grid (`sweep_alu_f32_t14`, 2^14 threads) 13.9 ns, so the second dependent multiply-add costs nothing: below 4 steps an iteration costs the loop floor, which sweep4 and sweep5 measure (13.2 ns). `alu_ilp4_f32` (four independent chains) is 8% slower than `alu2_f32`: issue rate, not latency.
- dispatch: `tiny_store` 0.805 us, `tiny_copy` 0.994 us (a device load adds 0.19 us). `calib_tiny`, which loads what the previous dispatch stored, measured 2.58 and 1.76 us, each time as the first job of its batch; sweep4 measures the same kernel at 0.99 us on a warm GPU. Fitted `t_dispatch_us` 0.63.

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

Why the 16 KB chase takes 47.4 ns per load here and 36.4 ns in sweep2: both walk 128 lines that stay in the L1, so neither reaches another memory level. The jobs differ in two ways. The `sweep2` step is
`idx = (idx + s[idx] + 32) & mask`, three dependent integer ops; the `sweep3` step has a multiply as well, four. And a `sweep3` dispatch has 2048 loads where a `sweep2` dispatch has 4096, so the fixed
per-dispatch cost (0.63 us) is spread over half as many: 0.31 ns per load against 0.15 ns. (The `sweep3` kernel starts each dispatch by loading `d[0]`, which the previous dispatch stored; on a warm GPU
that costs nothing more, sweep4.) That accounts for 0.15 ns of the 11 ns; the rest is consistent with the extra multiply, but no job measures an integer multiply alone. The model charges both chases
the loop floor plus one `l1` per load and misses them by +15% (sweep2) and -7% (sweep3).

### sweep4

`validation/jobs/sweep4` holds ten dispatch jobs and ten loops of dependent steps (kernels in `sweep4/kernels.metal`; `tiny`, `tiny_copy`, `tiny_store` and `copy_f32` are those of
the calib and sweep2 sets). The dispatch jobs ask whether a dispatch that loads what the previous dispatch of the pass stored waits for that store. Median GPU time per
dispatch in us, cold (sweep4-run1, run2 and run3, where these jobs came first in the batch, on a GPU coming out of idle) and warm (the mean of sweep4-warm1 and warm2, the same
jobs after two heavy ones):

| job | what it does | cold, three runs | warm |
|---|---|---|---|
| `tiny_store` | one thread stores a word and loads nothing | 2.53, 1.40, 1.44 | 0.775 |
| `tiny_copy` | one thread loads one buffer and stores another | 1.75, 1.03, 1.39 | 1.014 |
| `tiny_rmw` | `calib_tiny`: one thread loads the word the previous dispatch stored, adds, stores it | 1.20, 1.01, 1.30 | 0.994 |
| `tiny_rmw_auto` | the same with `inner` chosen by the timing probe (Timing semantics) instead of a fixed 1000 | 1.14, 1.14, 1.28 | 1.022 |
| `raw_far` | one thread loads `d[0]` and stores `d[64]`: the buffer the previous dispatch wrote, not the line | 1.06, 1.00, 1.21 | 0.994 |
| `rmw_32` | 32 threads, each loads and stores its own word | 0.83, 0.83, 1.02 | 0.831 |
| `rmw_1k` | the same on 2^10 threads | 0.88, 0.88, 1.06 | 0.877 |
| `copy_1k` | `copy_f32` on 2^10 elements: the traffic of `rmw_1k` without the read-after-write | 0.87, 0.87, 1.04 | 0.866 |
| `rmw_4mb` | `rmw_f32` on 2^20 elements (4 MB) | 11.25, 11.26, 11.26 | - |
| `copy_4mb` | `copy_f32` on 2^20 elements | 11.20, 11.20, 11.20 | - |

On a warm GPU a load of what the previous dispatch stored costs nothing measurable: `tiny_rmw` 0.994 us against `tiny_copy` 1.014, `rmw_1k` 0.877 against `copy_1k` 0.866,
`rmw_4mb` 11.25 against `copy_4mb` 11.20. The model has no read-after-write term. Cold, the same jobs take up to 3.3 times as long (`tiny_store`, the first job of
sweep4-run1). `calib_tiny`'s 2.58 and 1.76 us were measured the same way, as the first job of the calib batch, so the cold measurements are left out of the fit (Fit, cold
start). The ten loops are in the tables of sweep5.

### sweep5

`validation/jobs/sweep5` holds 16 loops of dependent steps and `sweep5_warm`, the 2^18-thread `dep8_f32` run first to warm the GPU (not a case). With the ten loops of sweep4 they
measure one kernel shape: each thread runs `p.k` = 4096 iterations of a chain of dependent steps, `x = x * x + c` on float (`dep<n>_f32`, n steps per iteration) or
`x = (x ^ c) + e` on uint (`dep<n>_u32`, two dependent integer ops per step); `dep<n>x2_f32` runs two independent chains of n steps. Groups of 64 threads. The two sweep5 runs
agree within 1%. At 2^10 threads, where the GPU is far from full:

| kernel | dependent ops per iteration | us | ns per iteration |
|---|---|---|---|
| `dep1_f32`, `dep2_f32`, `dep4_f32`, `dep4x2_f32`, `dep1_u32` | 1 to 4 | 54.1 | 13.2 |
| `dep8_f32`, `dep4_u32` | 8 | 64.25 | 15.7 |
| `dep8x2_f32` | 8, twice | 72.09 | 17.6 |
| `dep16_f32`, `dep8_u32` | 16 | 104.9, 105.0 | 25.6 |
| `dep32_f32` | 32 | 186.18 | 45.5 |

An iteration costs 13.2 ns up to 4 dependent ops, the loop control alone (counter, compare, branch), then 5.75 ns plus 1.24 ns per dependent op, float and integer alike.
These are the starting values of `t_iter_ns`, `t_loop_ns` and `t_step_ns`; the fit gives 13.1, 5.73 and 1.23. A second chain of 8 adds 1.9 ns per iteration, which the model
does not charge: it predicts `dep8x2_f32` at the time of `dep8_f32` (-10%).

Across grid sizes (us, and in brackets ps per thread and iteration, the time over threads times 4096):

| kernel | 2^10 | 2^13 | 2^14 | 2^15 | 2^16 | 2^17 | 2^18 |
|---|---|---|---|---|---|---|---|
| `dep8_f32` | 64.25 | 66.77 | 119.54 (1.78) | 177.99 (1.33) | 304.44 (1.13) | 570.58 (1.06) | 1105.08 (1.03) |
| `dep1_f32` | 54.09 | | 56.59 (0.84) | | 221.08 (0.82) | | 769.92 (0.72) |
| `dep32_f32` | 186.18 | | 365.23 (5.44) | | | | 4319.93 (4.02) |
| `dep8x2_f32` | 72.09 | | | | | | 2131.83 (1.99) |

`dep8_f32` also ran at 2^11 and 2^12 threads (64.13 and 64.17 us). Up to 2^13 threads the time is flat: the GPU is not full and one thread's serial time binds. Past it
the time grows with the threads, and the cost per thread and iteration falls toward a floor set by the arithmetic: at 2^18, 0.126 ps per multiply-add for `dep8_f32`,
`dep32_f32` and `dep8x2_f32` (7.9e12 multiply-adds per second), and 0.72 ps per iteration for `dep1_f32`, whose single multiply-add leaves the loop control to bind
(1.4e12 iterations per second). In between the time is above both bounds: `dep8_f32` at 2^14 takes 119.5 us where its serial time is 64 us and its throughput time 68 us.
DESIGN.md "Timing model (WP-F)" gives the ALU term that follows from these tables.

### Fit

The generated block at the end of this section (between the `fit-report` markers, written by `python3 -m metalemu.timing fit --report validation/README.md`) holds the hold-out rule, the per-case table,
the leave-one-family-out table and the 2 GB hold-out. Held-out cases are neighbours of fitted ones, so that rule tests interpolation, not unseen kernels; leave-one-family-out is the stricter test.
The cache-transition constants (`bw_cache`, `cache_s0`, `cache_p`) are ill determined: the calib sizes do not fix them and the `sweep_copy` sizes only bracket the transition (the held-out `sweep_copy_f32_n23`, 2^23 elements, is the worst held-out error, -26%, and the one case over 25%).

Which fit each number comes from:

| number | fit | training set |
|---|---|---|
| per-case table and its summary | the stored constants, `timing_constants.json` | all eleven runs, the 87 in-sample cases; the measured time is the mean of the runs that measured the job |
| leave-one-family-out table | one refit per family | all eleven runs, every family but the one left out |
| 2 GB hold-out | one refit | every case but `sweep3_chase_2gb` |

The target (DESIGN.md "Timing model (WP-F)", Accuracy) is a median under 25% in every family left out; it holds for all twelve families. Single cases can be worse than their
family's median: `dep` left out misses `sweep5_dep32_f32_t10` by +86%, because without the dep family no case has a chain long enough to fix `t_step_ns`, and `triad` left
out misses `calib_triad_f32_4mb` by -27%. The sweep2 and sweep3 families are never left out, because each is the only data for the constants it measures.

The latency constants of `miss_latency` rest on the six sweep3 chases and the three sweep2 chases, and several curves fit those nine equally well. Unconstrained, the fit from the
starting values reaches one with DRAM faster than the system-level cache (`slc_latency` 307 ns, `dram_latency` 187 ns), and from other starting values one with the levels in
order at other sizes (`slc_cap` 3.9 MB, `slc_latency` 122 ns, `dram_latency` 307 ns); their summed squared log errors are within 0.1% of each other. The fit therefore requires
`mem_latency <= slc_latency <= dram_latency` (`ORDERED` in `metalemu/timing_calib.py`). The stored values (`slc_cap` 126 MB, `slc_latency` 304 ns, `dram_latency` 478 ns)
are one curve through the nine chases, not separate measurements of each cache level.

<!-- fit-report:begin (generated by python3 -m metalemu.timing fit --report validation/README.md) -->

Runs fitted against (directories under `validation/results/`): 2026-12-12-m5max, 2026-12-13-m5max-bridge, 2026-12-13-m5max-sweep2, 2026-12-13-m5max-sweep3, 2026-12-15-m5max-sweep4-run1, 2026-12-15-m5max-sweep4-run2, 2026-12-15-m5max-sweep4-run3, 2026-12-15-m5max-sweep4-warm1, 2026-12-15-m5max-sweep4-warm2, 2026-12-15-m5max-sweep5-run1, 2026-12-15-m5max-sweep5-run2 (calib, sweep and sweep2 to sweep5 jobs, M5 Max, macOS 27.2.1). The constants are fitted on all of these runs together, and the `measured us` column is the mean of the median GPU times of the runs. 126 cases: 87 in-sample, 39 held out (the two `calib_fill` jobs only check outputs, `sweep5_warm` only warms the GPU, and `calib_tiny` was only measured cold: none is a timing case). `error` is predicted over measured minus 1; `run spread` is (max - min) / mean of a case's times over the runs that measured it (0 for a case measured once); `binding` is the model's largest term. Counters and op counts are measured by the emulator (`run_emulator.py --ops`, stored in `validation/data/calib-counters`, fitted with `--counters`); only `ilp` and `lilp` are hand-set (`metalemu.timing_calib.HAND`).

Hold-out rule: Within each family of cases, ordered by size (copy and triad: MB per buffer; threadgroup sweeps: threads per group; matvec: token columns; sweeps: log2 size), the cases at positions 1, 4, 7, ... (0-based) are held out; the rest are in-sample. The rule was fixed before any fit. The first case of every family is in-sample, which keeps the tiny-dispatch and 32-thread-group anchors in the fit.

Cold start: Measured while the GPU clock was still rising from idle: calib_tiny, the first job of the calib batch, in 2026-12-12-m5max and 2026-12-13-m5max-bridge, and the first eight sweep4 dispatch jobs in 2026-12-15-m5max-sweep4-run1 to run3 (sweep4-warm1 and warm2 measure them after a warm-up). These measurements are left out of every fit.

Per case, for the stored constants (the fit on all of the runs named at the start of this block):

```
case                         family        split     measured us  predicted us    error run spread  binding
-----------------------------------------------------------------------------------------------------------
calib_copy_f32_4mb           copy          fit             11.38         11.49    +1.0%       3.1%  launch
calib_copy_f32_64mb          copy          held-out       247.06        239.94    -2.9%       0.4%  dram
calib_copy_f32_256mb         copy          fit            984.29       1070.45    +8.8%       0.3%  dram
calib_triad_f32_4mb          triad         fit             19.43         16.39   -15.7%       7.5%  dram
calib_triad_f32_64mb         triad         held-out       369.51        395.22    +7.0%       0.5%  dram
calib_triad_f32_256mb        triad         fit           1805.81       1583.23   -12.3%      36.5%  dram
calib_alu_f32                alu           fit          11462.96      11359.21    -0.9%       0.4%  alu
calib_alu_f16                alu           held-out     11484.37      11359.21    -1.1%       0.5%  alu
calib_alu_u32                alu           fit          11371.84      11359.22    -0.1%       0.5%  alu
calib_tg_alu_f32_wg32        tg_alu        fit          11455.39      11359.21    -0.8%       0.8%  alu
calib_tg_alu_f32_wg128       tg_alu        held-out     11456.16      11359.21    -0.8%       0.9%  alu
calib_tg_alu_f32_wg256       tg_alu        fit          11461.68      11359.21    -0.9%       1.0%  alu
calib_tg_alu_f32_wg512       tg_alu        fit          11492.53      11359.21    -1.2%       1.1%  alu
calib_tg_alu_f32_wg1024      tg_alu        held-out     11519.53      11359.21    -1.4%       1.3%  alu
calib_tg_copy_f32_wg32       tg_copy       fit            365.18        348.24    -4.6%       2.2%  launch
calib_tg_copy_f32_wg128      tg_copy       held-out       252.86        239.94    -5.1%       6.4%  dram
calib_tg_copy_f32_wg256      tg_copy       fit            250.93        239.94    -4.4%       5.5%  dram
calib_tg_copy_f32_wg512      tg_copy       fit            250.69        239.94    -4.3%       4.1%  dram
calib_tg_copy_f32_wg1024     tg_copy       held-out       251.73        239.94    -4.7%       6.9%  dram
calib_matvec_f32_1           matvec_f32    fit            418.88        443.08    +5.8%       4.0%  dram
calib_matvec_f32_2           matvec_f32    held-out       437.57        443.20    +1.3%       4.8%  dram
calib_matvec_f32_3           matvec_f32    fit            416.82        443.34    +6.4%       5.5%  dram
calib_matvec_f32_4           matvec_f32    fit            421.03        443.48    +5.3%       2.9%  dram
calib_matvec_f32_5           matvec_f32    held-out       427.43        443.63    +3.8%       2.0%  dram
calib_matvec_f32_6           matvec_f32    fit            420.71        443.79    +5.5%       2.7%  dram
calib_matvec_f32_7           matvec_f32    fit            442.38        443.94    +0.4%       0.3%  dram
calib_matvec_f32_8           matvec_f32    held-out       443.97        444.09    +0.0%       1.1%  dram
calib_matvec_f16_1           matvec_f16    fit            241.87        263.68    +9.0%       2.1%  alu
calib_matvec_f16_2           matvec_f16    held-out       235.73        263.71   +11.9%       1.2%  alu
calib_matvec_f16_3           matvec_f16    fit            253.26        263.80    +4.2%       3.6%  alu
calib_matvec_f16_4           matvec_f16    fit            250.80        264.17    +5.3%       0.9%  alu
calib_matvec_f16_5           matvec_f16    held-out       253.93        265.60    +4.6%       0.4%  alu
calib_matvec_f16_6           matvec_f16    fit            270.01        270.10    +0.0%       2.7%  alu
calib_matvec_f16_7           matvec_f16    fit            283.21        282.42    -0.3%       0.9%  alu
calib_matvec_f16_8           matvec_f16    held-out       300.73        312.22    +3.8%       0.7%  alu
sweep_copy_f32_n10           sweep_copy    fit              0.87          0.92    +6.1%       1.3%  dispatch
sweep_copy_f32_n11           sweep_copy    held-out         0.87          0.93    +7.4%       2.1%  dispatch
sweep_copy_f32_n12           sweep_copy    fit              0.91          0.95    +5.0%       3.3%  dispatch
sweep_copy_f32_n13           sweep_copy    fit              0.95          0.99    +4.0%       0.2%  dispatch
sweep_copy_f32_n14           sweep_copy    held-out         1.05          1.07    +1.3%       1.0%  dispatch
sweep_copy_f32_n15           sweep_copy    fit              1.21          1.22    +1.1%       0.2%  dispatch
sweep_copy_f32_n16           sweep_copy    fit              1.46          1.53    +4.9%       1.3%  launch
sweep_copy_f32_n17           sweep_copy    held-out         1.82          2.15   +18.3%       0.5%  launch
sweep_copy_f32_n18           sweep_copy    fit              3.18          3.40    +7.0%       0.2%  launch
sweep_copy_f32_n19           sweep_copy    fit              5.85          6.10    +4.3%       0.9%  launch
sweep_copy_f32_n20           sweep_copy    held-out        10.96         11.49    +4.8%       0.1%  launch
sweep_copy_f32_n21           sweep_copy    fit             22.18         22.35    +0.8%       0.2%  launch
sweep_copy_f32_n22           sweep_copy    fit             44.67         44.08    -1.3%       0.1%  launch
sweep_copy_f32_n23           sweep_copy    held-out       117.97         87.53   -25.8%       1.8%  launch
sweep_copy_f32_n24           sweep_copy    fit            248.30        239.94    -3.4%       2.4%  dram
sweep_copy_f32_n25           sweep_copy    fit            509.81        535.52    +5.0%       0.3%  dram
sweep_copy_f32_n26           sweep_copy    held-out       994.51       1070.45    +7.6%       2.2%  dram
sweep_alu_f32_t05            sweep_alu     fit             54.52         54.48    -0.1%       0.4%  alu
sweep_alu_f32_t06            sweep_alu     held-out        54.64         54.48    -0.3%       0.1%  alu
sweep_alu_f32_t07            sweep_alu     fit             54.62         54.48    -0.2%       0.3%  alu
sweep_alu_f32_t08            sweep_alu     fit             54.73         54.48    -0.4%       0.2%  alu
sweep_alu_f32_t09            sweep_alu     held-out        54.49         54.48    -0.0%       0.3%  alu
sweep_alu_f32_t10            sweep_alu     fit             54.41         54.49    +0.1%       0.6%  alu
sweep_alu_f32_t11            sweep_alu     fit             54.37         54.49    +0.2%       0.7%  alu
sweep_alu_f32_t12            sweep_alu     held-out        54.25         54.50    +0.5%       0.2%  alu
sweep_alu_f32_t13            sweep_alu     fit             55.96         54.54    -2.5%       0.9%  alu
sweep_alu_f32_t14            sweep_alu     fit             57.04         60.84    +6.7%       1.6%  alu
sweep_alu_f32_t15            sweep_alu     held-out       112.45        119.57    +6.3%       0.5%  alu
sweep_alu_f32_t16            sweep_alu     fit            222.70        208.08    -6.6%       0.3%  alu
sweep_alu_f32_t17            sweep_alu     fit            392.65        385.08    -1.9%       0.3%  alu
sweep_alu_f32_t18            sweep_alu     held-out       775.19        739.08    -4.7%       0.6%  alu
sweep_alu_f32_t19            sweep_alu     fit           1488.90       1447.09    -2.8%       0.4%  alu
sweep_alu_f32_t20            sweep_alu     fit           2899.00       2863.11    -1.2%       0.6%  alu
sweep_alu_f32_t21            sweep_alu     held-out      5764.09       5695.14    -1.2%       1.0%  alu
sweep_matvec_f32_r0064       sweep_matvec  fit            196.97        179.34    -8.9%       0.4%  alu
sweep_matvec_f32_r0128       sweep_matvec  held-out       196.97        199.47    +1.3%       0.3%  alu
sweep_matvec_f32_r0256       sweep_matvec  fit            198.26        207.61    +4.7%       0.2%  alu
sweep_matvec_f32_r0512       sweep_matvec  fit            216.30        213.00    -1.5%       0.2%  alu
sweep_matvec_f32_r1024       sweep_matvec  held-out       226.65        222.93    -1.6%       2.6%  alu
sweep_matvec_f32_r2048       sweep_matvec  fit            244.41        242.80    -0.7%       1.2%  alu
sweep_matvec_f32_r4096       sweep_matvec  fit            292.73        283.85    -3.0%       1.0%  alu
sweep2_chase_l1_16kb         sweep2_chase  fit            149.00        171.70   +15.2%       0.0%  alu
sweep2_chase_slc_16mb        sweep2_chase  fit            407.85        409.14    +0.3%       0.0%  alu
sweep2_chase_dram_512mb      sweep2_chase  fit            409.75        409.14    -0.1%       0.0%  alu
sweep2_tiny_store            sweep2_dispatch fit              0.81          0.83    +3.3%       0.0%  dispatch
sweep2_tiny_copy             sweep2_dispatch fit              0.99          0.89   -10.8%       0.0%  dispatch
sweep2_alu2_f32              sweep2_alu    fit             56.75         60.85    +7.2%       0.0%  alu
sweep2_alu_ilp4_f32          sweep2_alu    fit             61.47         60.83    -1.0%       0.0%  alu
sweep2_matvec_reread_f32_r0256 sweep2_matvec fit            199.27        164.53   -17.4%       0.0%  alu
sweep3_chase_16kb            sweep3_chase  fit             97.03         89.88    -7.4%       0.0%  alu
sweep3_chase_1mb             sweep3_chase  fit            272.71        275.28    +0.9%       0.0%  alu
sweep3_chase_16mb            sweep3_chase  fit            710.52        700.85    -1.4%       0.0%  alu
sweep3_chase_128mb           sweep3_chase  fit            921.37        893.86    -3.0%       0.0%  alu
sweep3_chase_512mb           sweep3_chase  fit           1374.88       1376.07    +0.1%       0.0%  alu
sweep3_chase_2gb             sweep3_chase  fit           1472.94       1471.92    -0.1%       0.0%  alu
sweep4_tiny_store            sweep4_dispatch fit              0.78          0.83    +7.3%       1.3%  dispatch
sweep4_tiny_copy             sweep4_dispatch held-out         1.01          0.89   -12.6%       0.8%  dispatch
sweep4_tiny_rmw              sweep4_dispatch fit              0.99          0.86   -13.6%       3.3%  dispatch
sweep4_tiny_rmw_auto         sweep4_dispatch fit              1.02          0.86   -15.9%       7.6%  dispatch
sweep4_raw_far               sweep4_dispatch held-out         0.99          0.86   -13.6%       1.6%  dispatch
sweep4_rmw_32                sweep4_dispatch fit              0.83          0.91    +9.8%       1.5%  dispatch
sweep4_rmw_1k                sweep4_dispatch fit              0.88          0.92    +5.1%       0.1%  dispatch
sweep4_copy_1k               sweep4_dispatch held-out         0.87          0.92    +6.5%       0.1%  dispatch
sweep4_rmw_4mb               sweep4_dispatch fit             11.25         11.49    +2.1%       0.1%  launch
sweep4_copy_4mb              sweep4_dispatch fit             11.20         11.49    +2.6%       0.0%  launch
sweep4_dep4_f32_t05          dep           fit             54.63         54.54    -0.2%       0.5%  alu
sweep4_dep1_f32_t10          dep           held-out        54.09         54.48    +0.7%       0.0%  alu
sweep4_dep1_u32_t10          dep           fit             54.07         54.53    +0.8%       0.0%  alu
sweep4_dep2_f32_t10          dep           fit             54.08         54.51    +0.8%       0.1%  alu
sweep4_dep4_f32_t10          dep           held-out        54.10         54.55    +0.8%       0.2%  alu
sweep4_dep4_u32_t10          dep           fit             64.25         64.80    +0.9%       0.0%  alu
sweep4_dep8_f32_t10          dep           fit             64.25         64.78    +0.8%       0.1%  alu
sweep4_dep4x2_f32_t10        dep           held-out        54.12         54.49    +0.7%       0.2%  alu
sweep5_dep8_u32_t10          dep           fit            105.04        105.26    +0.2%       0.1%  alu
sweep5_dep16_f32_t10         dep           fit            104.88        105.24    +0.3%       0.0%  alu
sweep5_dep8x2_f32_t10        dep           held-out        72.09         64.71   -10.2%       0.5%  alu
sweep5_dep32_f32_t10         dep           fit            186.18        186.20    +0.0%       0.1%  alu
sweep5_dep8_f32_t11          dep           fit             64.13         64.79    +1.0%       0.0%  alu
sweep5_dep8_f32_t12          dep           held-out        64.17         64.80    +1.0%       0.1%  alu
sweep5_dep8_f32_t13          dep           fit             66.77         65.04    -2.6%       0.2%  alu
sweep5_dep1_f32_t14          dep           fit             56.59         60.84    +7.5%       0.0%  alu
sweep4_dep8_f32_t14          dep           held-out       119.54        104.64   -12.5%       0.5%  alu
sweep5_dep32_f32_t14         dep           fit            365.23        361.52    -1.0%       0.4%  alu
sweep5_dep8_f32_t15          dep           fit            177.99        172.39    -3.1%       0.1%  alu
sweep5_dep1_f32_t16          dep           held-out       221.08        208.07    -5.9%       0.0%  alu
sweep5_dep8_f32_t16          dep           fit            304.44        307.88    +1.1%       0.5%  alu
sweep5_dep8_f32_t17          dep           fit            570.58        578.87    +1.5%       0.1%  alu
sweep5_dep1_f32_t18          dep           held-out       769.92        739.08    -4.0%       0.0%  alu
sweep4_dep8_f32_t18          dep           fit           1105.08       1120.85    +1.4%       0.7%  alu
sweep5_dep8x2_f32_t18        dep           fit           2131.83       2125.10    -0.3%       0.3%  alu
sweep5_dep32_f32_t18         dep           held-out      4319.93       4202.13    -2.7%       0.8%  alu
```

Summary of that table:

```
in-sample  n=87  median |error|   2.5%   mean   3.8%   max  17.4%   within 25%: 87/87   bias +0.2%
held-out   n=39  median |error|   3.8%   mean   5.1%   max  25.8%   within 25%: 38/39   bias -0.6%
all        n=126 median |error|   2.8%   mean   4.2%   max  25.8%   within 25%: 125/126   bias -0.1%
run-to-run spread of the measurement itself (the cases measured in both the 2026-12-12 and the bridge run): median 0.5%, max 36.5%
```

The largest in-sample error is `sweep2_matvec_reread_f32_r0256` (-17%).

Leave-one-family-out. Training set of every row: all of the runs named at the start of this block, every family but the one left out (its in-sample and held-out cases alike); the left-out family's own constants are never seen. This is not the stored fit. `worst case` is the family's case with the largest error in that fit:

```
family left out    n  median |error|  max |error|     bias  worst case                   constants nothing else fixes (left neutral)
------------------------------------------------------------------------------------------------------------------------------------
copy               3            3.6%        12.8%    +2.7%  calib_copy_f32_256mb         -
triad              3           17.9%        26.9%   -15.0%  calib_triad_f32_4mb          -
alu                3            0.7%         0.9%    -0.5%  calib_alu_f16                -
tg_alu             5            0.9%         1.4%    -1.1%  calib_tg_alu_f32_wg1024      -
tg_copy            5            7.8%         9.5%    -8.1%  calib_tg_copy_f32_wg32       -
matvec_f32         8            6.1%         8.0%    +5.1%  calib_matvec_f32_3           -
matvec_f16         8           14.4%        23.0%   +11.8%  calib_matvec_f16_2           -
sweep_copy        17            8.1%        24.0%    +5.6%  sweep_copy_f32_n23           -
sweep_alu         17            0.8%        10.9%    -0.1%  sweep_alu_f32_t15            -
sweep_matvec       7            5.7%        15.5%    -6.0%  sweep_matvec_f32_r0064       -
sweep4_dispatch   10            5.0%        18.6%    -4.8%  sweep4_tiny_rmw_auto         -
dep               26           15.5%        86.4%   +23.9%  sweep5_dep32_f32_t10         -
```

In the last column, a fit that leaves a family out sets the constants only that family determines (the ones listed in `NEUTRAL` in `metalemu/timing_calib.py`) to a neutral value, because no other family fixes them. The column names those that stayed at the neutral value in that fit; `-` means none did. A constant no case responds to is not listed. The sweep2 and sweep3 families are not left out: each is the only data for the constants it measures, so predicting it from the rest would test nothing; they stay in every fit.

Held-out job: sweep3_chase_2gb predicted from a fit on every other case (it never saw this one): 1381.7 us against 1472.9 us measured (-6.2%) (that fit: dram_latency 308 ns, tlb_latency 326 ns, tlb_reach 164 MB).

Naive roofline for the f32 matvec at 1 column (unique bytes / 524 GB/s, the fitted `bw_dram_gbs` in `metalemu/timing_constants.json`): 257 us predicted against 419 us measured (-39%). The model gives 443 us (+6%): each thread walks 127 cache lines of its own row and waits for each, a delay the roofline does not have and the streaming time adds to.

<!-- fit-report:end -->
