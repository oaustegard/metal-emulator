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
    validation/jobs/              job sets: calib/ (38 jobs + kernels.metal + reference.json), sweep/ (41), erisinky/ (23)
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
(`one` is the median GPU time of one dispatch in ms from the probe; `inner` is 1 if `one >= target_ms`) dispatches per command buffer, `warmup` + `reps` command buffers. GPU time of a rep = `(gpuEndTime - gpuStartTime)*1000/inner` us.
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
`erisinky/` has 23 decode-kernel jobs of the third-party erisinky engine, generated by `tools/erisinky/run_all.py`; their
references are in `tools/erisinky/cases.py`, not in `reference.json`.

The emulator runs the calib jobs except the 64 MB and 256 MB variants (34 of 38, about 2 minutes) and all 34 match the reference, including
`calib_alu_f16`, because half expressions round once per statement as Metal's fused multiply-add does (DESIGN.md, Decisions).

## Timing model (`metalemu/timing.py`)

`metalemu/timing.py` predicts the GPU time of one dispatch from an emulator report (`python3 -m metalemu.timing predict REPORT.json`);
`python3 -m metalemu.timing fit` fits its constants to Mac results.

One dispatch inside a pass: `total = dispatch + max(launch, body)`, `body = max(T) + overlap_leak*(sum(T) - max(T))` over the terms
dram, alu, tg_memory, barriers, collectives, atomics. The DRAM term is `mem_latency + sum(128*lines/efficiency)/bandwidth(S)`, with
`bandwidth(S) = bw_dram + (bw_cache - bw_dram)/(1 + (S/s0)^p)` for working set S and a stride efficiency `1/(1 + stride_penalty*(lpa-1)/31)`
from the optional per-buffer counters `simd_accesses`, `simd_lines` (`lpa` = lines per SIMD access; the emulator does not report these counters). The ALU term weighs ops by kind
(`fp32`, `fp16`, `conv`, `int`, `transcendental`) and bounds the rate by `min(peak, ilp*chain_rate)` and a serial floor. Launch is
`threadgroups * tg_launch_ns`. Output: predicted us, per-term breakdown, the binding term, `assumptions`.

Missing counters give `None` for that term and `lower_bound = True`, never zero. Constants without data behind them (c_fp16, c_trans,
mem_latency_us, latency_ns, tg_bw_gbs, barrier_latency_ns, tg_concurrency, collective_latency_ns, simd_concurrency, atomic_ns) are
status `prior` in `timing_constants.json`, listed in `prior_terms`, and dropped with `use_priors=False`. Barrier, threadgroup-memory, collective and atomic
costs are therefore unmeasured. A set of jobs timing threadgroup barriers on the Mac (not written) would fix them.

Op-count convention (op counts come from `metalemu.timing_calib.analytic`, which derives them from the calib kernels' source; the emulator produces none): ALU instructions per thread; loop counters and address arithmetic count
as `int`; loads, stores and branches count for nothing; `ilp` is the number of independent chains. Rate constants are tied to this convention and
must be refitted when the emulator supplies counts.

Counters: `python3 -m metalemu.timing fit --counters DIR` takes counters from `run_emulator.py` output (`<job>/report.json`, which has the
line counters); without `--counters` it uses `metalemu.timing_calib.analytic`, and the fit below uses those. On the calib jobs run in the
emulator, its threads, threadgroups, simdgroups, barriers and per-buffer line counts equal the analytic ones exactly (0 mismatches).

Emulator-side workflow: `python3 validation/run_emulator.py --out DIR validation/jobs/calib`, then
`python3 validation/compare.py DIR validation/jobs/calib/reference.json` for the functional check (or `compare.py DIR MAC_RESULTS_DIR` against a Mac run),
then `python3 -m metalemu.timing fit --counters DIR` or `predict DIR/<job>/report.json` for timing.

### The f32 matvec gap

Measured 0.415 ms for the one-column 8192x4096 f32 matvec; the naive roofline (unique bytes over streaming bandwidth) gives about 0.25 ms. Each lane reads
its own row, so one SIMD load touches 32 lines. The model charges that with `stride_penalty` (fitted 0.63) and lands within 1%. Without the coalescing
counters it assumes coalesced access and underpredicts by about 35%, which is the leave-one-family-out row for matvec_f32 below.

### Fit

Held-out rule, fixed before fitting: within each family, ordered by size, positions 1, 4, 7, ... are held out (13 of 36 cases). Held-out cases are
neighbours of fitted ones, so this tests interpolation, not unseen kernels; the leave-one-family-out table is the stricter test. The cache-transition constants
(bw_cache, s0, p) are ill determined: two quite different triples fit equally well. The dispatch family is the single `calib_tiny` case, the only
measurement of the fixed dispatch overhead, so the left-out prediction has no data for it (71% error).

<!-- fit-report:begin (generated by python3 -m metalemu.timing fit --report validation/README.md) -->

Runs fitted against: metal.json, metal-rerun.json (metal-calib, 2026-12-12, M5 Max, macOS 27.2.1). 36 cases: 23 in-sample, 13 held out. Counters are analytic (`metalemu.timing_calib.analytic`); `--counters DIR` fits emulator-run counters instead, which equal the analytic ones on the calib jobs.

Hold-out rule: Within each family of cases, ordered by size (copy and triad: MB per buffer; threadgroup sweeps: threads per group; matvec: token columns; sweeps: log2 size), the cases at positions 1, 4, 7, ... (0-based) are held out; the rest are in-sample. The rule was fixed before any fit. The first case of every family is in-sample, which keeps the tiny-dispatch and 32-thread-group anchors in the fit.

```
case                         family        split     measured us  predicted us    error run spread  binding
-----------------------------------------------------------------------------------------------------------
calib_tiny                   dispatch      fit              1.29          1.28    -0.7%       0.3%  dispatch
calib_copy_f32_4mb           copy          fit             11.07         11.87    +7.3%       0.1%  launch
calib_copy_f32_64mb          copy          held-out       245.01        249.02    +1.6%       0.8%  dram
calib_copy_f32_256mb         copy          fit            999.02        994.84    -0.4%       1.2%  dram
calib_triad_f32_4mb          triad         fit             19.23         19.25    +0.1%       4.2%  dram
calib_triad_f32_64mb         triad         held-out       370.43        373.84    +0.9%       1.1%  dram
calib_triad_f32_256mb        triad         fit           1478.31       1493.18    +1.0%       0.3%  dram
calib_alu_f32                alu           fit          11488.34      11591.45    +0.9%       0.1%  alu
calib_alu_f16                alu           held-out     11521.67      11591.45    +0.6%       0.1%  alu
calib_alu_u32                alu           fit          11407.42      11391.59    -0.1%       0.2%  alu
calib_tg_alu_f32_wg32        tg_alu        fit          11483.79      11591.45    +0.9%       0.1%  alu
calib_tg_alu_f32_wg128       tg_alu        held-out     11488.48      11591.45    +0.9%       0.1%  alu
calib_tg_alu_f32_wg256       tg_alu        fit          11623.82      11591.45    -0.3%       2.3%  alu
calib_tg_alu_f32_wg512       tg_alu        fit          11750.33      11591.45    -1.4%       3.5%  alu
calib_tg_alu_f32_wg1024      tg_alu        held-out     11599.09      11591.45    -0.1%       0.2%  alu
calib_tg_copy_f32_wg32       tg_copy       fit            366.26        343.74    -6.1%       0.0%  launch
calib_tg_copy_f32_wg128      tg_copy       held-out       249.64        249.02    -0.2%       0.4%  dram
calib_tg_copy_f32_wg256      tg_copy       fit            248.58        249.02    +0.2%       0.1%  dram
calib_tg_copy_f32_wg512      tg_copy       fit            250.30        249.02    -0.5%       1.4%  dram
calib_tg_copy_f32_wg1024     tg_copy       held-out       248.73        249.02    +0.1%       0.2%  dram
calib_matvec_f32_1           matvec_f32    fit            414.86        417.84    +0.7%       4.5%  dram
calib_matvec_f32_2           matvec_f32    held-out       415.04        415.74    +0.2%       5.1%  dram
calib_matvec_f32_3           matvec_f32    fit            418.21        414.73    -0.8%       4.7%  dram
calib_matvec_f32_4           matvec_f32    fit            418.02        416.40    -0.4%       6.0%  dram
calib_matvec_f32_5           matvec_f32    held-out       423.87        422.58    -0.3%       6.3%  dram
calib_matvec_f32_6           matvec_f32    fit            427.60        428.75    +0.3%       7.0%  dram
calib_matvec_f32_7           matvec_f32    fit            434.01        434.92    +0.2%       5.9%  dram
calib_matvec_f32_8           matvec_f32    held-out       439.60        441.09    +0.3%       5.4%  dram
calib_matvec_f16_1           matvec_f16    fit            244.76        247.14    +1.0%       0.7%  dram
calib_matvec_f16_2           matvec_f16    held-out       244.03        245.02    +0.4%       0.9%  dram
calib_matvec_f16_3           matvec_f16    fit            246.88        244.00    -1.2%       0.7%  dram
calib_matvec_f16_4           matvec_f16    fit            248.51        247.25    -0.5%       0.5%  dram
calib_matvec_f16_5           matvec_f16    held-out       253.42        258.10    +1.8%       0.3%  dram
calib_matvec_f16_6           matvec_f16    fit            266.33        268.95    +1.0%       0.0%  dram
calib_matvec_f16_7           matvec_f16    fit            281.23        279.80    -0.5%       0.5%  dram
calib_matvec_f16_8           matvec_f16    held-out       298.83        290.65    -2.7%       0.9%  dram
```

```
in-sample  n=23  median |error|   0.7%   mean   1.2%   max   7.3%   within 25%: 23/23   bias +0.0%
held-out   n=13  median |error|   0.4%   mean   0.8%   max   2.7%   within 25%: 13/13   bias +0.3%
all        n=36  median |error|   0.6%   mean   1.0%   max   7.3%   within 25%: 36/36   bias +0.1%
run-to-run spread of the measurement itself (first and second Mac run): median 0.7%, max 7.0%
```

Leave-one-family-out (fit on every other family, predict this one; the family's own constants are never seen):

```
family left out    n  median |error|  max |error|     bias  constants nothing else fixes (left neutral)
-------------------------------------------------------------------------------------------------------
dispatch           1           71.2%        71.2%   -71.2%  -
copy               3            1.5%        13.7%    +4.9%  -
triad              3            7.8%        20.4%   +12.0%  -
alu                3            0.9%         1.0%    +0.1%  c_fp16
tg_alu             5            0.8%         2.0%    -0.7%  -
tg_copy            5            0.7%        11.4%    -2.7%  -
matvec_f32         8           35.9%        36.9%   -35.8%  -
matvec_f16         8            8.9%        12.9%    -8.8%  c_conv
```

Naive roofline for the f32 matvec at 1 column (unique bytes / 572 GB/s, no stride term): 236 us predicted against 415 us measured (-43%); with the coalescing term the model gives 418 us (+1%). Without the `simd_accesses`/`simd_lines` counters the model assumes coalesced access and gives 270 us (-35%).

<!-- fit-report:end -->
