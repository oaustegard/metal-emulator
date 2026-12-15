"""Predict the GPU time of one kernel dispatch on an Apple M5 Max from the counters of an emulator run.

    python3 -m metalemu.timing predict REPORT.json [--ops OPS.json] [--no-priors]
    python3 -m metalemu.timing predict --job JOB.json [--measured RESULTS.json]   # runs the job (lines + ops), then predicts
    python3 -m metalemu.timing show                 # the constants, with where each came from
    python3 -m metalemu.timing fit [...]            # fit the constants to the calib jobs (metalemu.timing_calib)

The quantity predicted is what validation/mac/metal_run.swift measures: the GPU time of one
dispatch when dispatches follow each other in one command buffer (Metal's gpuStartTime to
gpuEndTime for the pass, divided by the dispatches in it). It includes the per-dispatch cost and
excludes command-buffer submission (about 140 us of wall time per submit-and-wait round trip).

Inputs
  counters  the `counters` object of a report (docs/DESIGN.md): threads, threadgroups, simdgroups,
            barriers, simd_collectives, atomics, tg_bytes{read,write}, buffers{index: {read, write,
            lines_read, lines_written}}. A whole report (with a "counters" key) is accepted. Two
            optional per-buffer counters tell the model how scattered the accesses are:
              simd_accesses  SIMD-group load/store instructions executed on the buffer
              simd_lines     distinct 128-byte lines they touched, summed over those instructions
            Their ratio is the coalescing factor (1 = the 32 lanes share a line, 32 = one line each).
  ops       optional (default: counters.ops, which an ops=True emulator run measures; DESIGN.md "Operation counts")
            {fp32, fp16, conv, int, transcendental, ilp}: the arithmetic the kernel executed,
            in ALU instructions (one fused multiply-add, add, compare, shift, address or loop-counter
            op counts 1; memory instructions and branches do not), summed over all threads. fp16 is
            half-precision arithmetic, conv is half<->float conversion (costed apart: on the M5 Max
            a conversion costs several times a half FMA, see the fit report). `ilp` is the number
            of independent dependency chains a thread runs (default 1; the emulator cannot measure it). `loads` is the
            number of load instructions (summed over all threads; the emulator counts it) and `lilp` how many of a thread's
            loads are in flight together (default `ilp`; also hand-set). `per_thread_max` (optional) is the same counts
            for the busiest thread of the dispatch, the one with the most fp32 + fp16 + int + transcendental ops; the
            emulator measures it, and the serial term uses it in place of the totals over the dispatched threads.
            Without op counts the ALU term is None and the prediction is a lower bound.

Model (all times in microseconds)
  total = dispatch + chain + max(launch, body)
  body  = dram + alu + tg_memory + barriers + collectives + atomics     (a thread waits, then computes: the terms add)
  dram  = mem_latency + 128 * lines / bandwidth(S)
          bandwidth(S) falls from bw_cache to bw_dram as the traffic S = 128 * unique lines grows past cache_s0
  alu   = max(throughput, serial)
          throughput = ops_eq / min(peak, ilp * chain_rate)           (ops_eq weighs op kinds; a GPU full of threads)
          serial     = steps * latency + load_waits * l1 + sum over buffers of line_waits_b * miss_latency(span_b)   (what one thread cannot skip)
          steps      = dependent instruction steps of the busiest thread = (fp32 + fp16 + int + c_trans * transcendental) / ilp,
                       the counts being per_thread_max; without it (hand counts), the totals over the dispatched threads / threads
                       (an independent chain overlaps the others; a half<->float conversion is no step: it rides on its load or arithmetic op)
          load_waits = times a thread stalls for a load that hits the L1 = loads / lilp (loads in flight together), the loads
                       being the busiest thread's (per_thread_max), or the total / threads without it
          line_waits = cache lines one thread fetches one after another: for each buffer, lines_read / threads - 1 (not below 0)
          span_b     = address span of the lines read from the buffer (counters span_lines_read * 128; lines_read * 128 when absent)
          miss_latency(S) = mem_latency + (slc_latency - mem_latency) * past(S, l2_cap) + (dram_latency - slc_latency) * past(S, slc_cap)
                            + tlb_latency * past(S, tlb_reach)          past(S, C) = 1 / (1 + (C / S) ** EDGE_P)
                          the wait for a line of a working set of S bytes: the L2, then the system-level cache, then DRAM, plus the
                          page-walk cost of a working set beyond what the TLBs map
          A grid too small to fill the GPU takes `serial` however little work it holds; a full one takes `throughput`.
  chain = chain_us when a buffer is both read and written: the next dispatch loads what this one stored
  launch = threadgroups * tg_launch_ns   (a front-end limit that does not overlap with the rest)
Constants live in timing_constants.json, each with a status (fitted, derived or prior) and its
provenance; a prediction names the priors it leaned on. Failures degrade to None, never to 0: a
missing counter makes its term None and the total a lower bound (`lower_bound`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

CONSTANTS_PATH = Path(__file__).with_name("timing_constants.json")
LINE = 128                        # bytes per cache line the counters use
EDGE_P = 4.0                      # sharpness of a capacity edge in miss_latency (a working set leaves a cache over about one octave)
MISS_CONSTS = ("mem_latency_us", "slc_latency_us", "dram_latency_us", "tlb_latency_us", "l2_cap_mb", "slc_cap_mb", "tlb_reach_mb")
TERMS = ("dram", "alu", "tg_memory", "barriers", "collectives", "atomics")
OP_KEYS = ("fp32", "fp16", "conv", "int", "transcendental")
EXTRA_OP_KEYS = ("ilp", "lilp", "loads")     # not summed into the arithmetic: parallelism of the thread, and its load count
THREAD_KEY = "per_thread_max"                # ops key: the counts of the busiest thread (the serial term's input)


class Constants:
    """The model's constants: values plus status/provenance, loaded from timing_constants.json."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.entries: dict = doc["constants"]

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Constants":
        return cls(json.loads(Path(path or CONSTANTS_PATH).read_text()))

    def __getitem__(self, name: str) -> float:
        return self.entries[name]["value"]

    def status(self, name: str) -> str:
        return self.entries[name]["status"]

    def is_prior(self, name: str) -> bool:
        return self.entries[name]["status"] == "prior"

    def with_values(self, **values) -> "Constants":
        doc = json.loads(json.dumps(self.doc))
        for k, v in values.items():
            doc["constants"][k]["value"] = float(v)
        return Constants(doc)

    def values(self) -> dict:
        return {k: e["value"] for k, e in self.entries.items()}

    def dump(self, path: Path | str | None = None) -> None:
        Path(path or CONSTANTS_PATH).write_text(json.dumps(self.doc, indent=1) + "\n")


_DEFAULT: Constants | None = None


def default_constants() -> Constants:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Constants.load()
    return _DEFAULT


@dataclass
class Prediction:
    total_us: float
    breakdown: dict                       # dispatch, dram, alu, tg_memory, barriers, collectives, atomics, launch, body (None = unknown)
    binding: str                          # the resource that sets the time: dispatch, launch or a term of the body
    lower_bound: bool                     # some term could not be computed, so total_us is a floor
    assumptions: list = field(default_factory=list)
    prior_terms: list = field(default_factory=list)   # terms above 1% of the total that lean on an unmeasured constant

    def to_dict(self) -> dict:
        return {"total_us": self.total_us, "binding": self.binding, "lower_bound": self.lower_bound,
                "breakdown": self.breakdown, "assumptions": self.assumptions, "prior_terms": self.prior_terms}

    def explain(self) -> str:
        parts = [f"{k} {v:.3f}" for k, v in self.breakdown.items() if v is not None] + \
                [f"{k} unknown" for k, v in self.breakdown.items() if v is None]
        s = f"{self.total_us:.3f} us{' (lower bound)' if self.lower_bound else ''}, bound by {self.binding}: " + ", ".join(parts)
        if self.prior_terms:
            s += f"; leans on unmeasured constants in {', '.join(self.prior_terms)}"
        return s


def bandwidth_gbs(traffic_bytes: float, c: Constants) -> float:
    """Streaming bandwidth in GB/s for a kernel whose unique traffic is `traffic_bytes`: bw_cache while
    it fits the system-level cache, bw_dram once it is well past cache_s0."""
    lo, hi = c["bw_dram_gbs"], c["bw_cache_gbs"]
    x = max(traffic_bytes, 1.0) / (c["cache_s0_mb"] * 2**20)
    return lo + (hi - lo) / (1.0 + x ** c["cache_p"])


def past(size: float, cap: float) -> float:
    """0 well below `cap`, 1 well above: how far a working set of `size` bytes is past a capacity of `cap` bytes."""
    return 1.0 / (1.0 + (cap / max(size, 1.0)) ** EDGE_P)


def miss_latency_us(span_bytes: float, c: Constants) -> float:
    """Wait in us for one cache line of a working set whose address span is `span_bytes`, fetched by a thread
    that cannot run ahead: the latency of the level that holds the working set, plus the TLB term."""
    mb = 2**20
    return (c["mem_latency_us"]
            + (c["slc_latency_us"] - c["mem_latency_us"]) * past(span_bytes, c["l2_cap_mb"] * mb)
            + (c["dram_latency_us"] - c["slc_latency_us"]) * past(span_bytes, c["slc_cap_mb"] * mb)
            + c["tlb_latency_us"] * past(span_bytes, c["tlb_reach_mb"] * mb))


def _counters(report: dict) -> dict:
    return report["counters"] if "counters" in report else report


def _num(d: dict, key: str, where: str = "counters"):
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or not math.isfinite(v):
        raise ValueError(f"{where}.{key} must be a finite number >= 0, got {v!r}")
    return v


def ops_from_counters(o: dict, ilp: float | None = None, lilp: float | None = None) -> dict:
    """The model's op dict from `counters.ops` of an ops=True run: the totals of fp32, fp16, conv, int, transcendental
    and loads, and `per_thread_max` (the busiest thread's counts) when the run measured it (fma, stores and the
    per_thread averages are not model inputs). `ilp` and `lilp` are not measurable
    here: pass them if known, else they are left out and the model assumes 1 (and lilp = ilp)."""
    out = {k: o[k] for k in OP_KEYS + ("loads",) if o.get(k) is not None}
    if isinstance(o.get(THREAD_KEY), dict):
        out[THREAD_KEY] = {k: o[THREAD_KEY][k] for k in OP_KEYS + ("loads",) if o[THREAD_KEY].get(k) is not None}
    if ilp is not None:
        out["ilp"] = ilp
    if lilp is not None:
        out["lilp"] = lilp
    return out


def predict(counters: dict, ops: dict | None = None, constants: Constants | None = None, use_priors: bool = True) -> Prediction:
    """Predicted GPU microseconds for one dispatch. See the module docstring for the model.

    counters: the report's counters (or a whole report). ops: optional op counts. With use_priors=False a
    term that needs an unmeasured constant is None instead of using its placeholder value."""
    c = constants or default_constants()
    k = _counters(counters)
    assumptions: list[str] = []
    if ops is None and isinstance(k.get("ops"), dict):
        ops = ops_from_counters(k["ops"])   # measured by the instrumented build (docs/DESIGN.md "Operation counts")
        assumptions.append("alu: op counts measured by the emulator (counters.ops)")
    prior_used: dict[str, set] = {}          # term -> prior constants it used
    lower_alu = False                        # the ALU term lacks an input (the load count)

    threads = _num(k, "threads")
    if threads is None:
        raise ValueError("counters.threads is required")
    groups = _num(k, "threadgroups")
    bd: dict = {t: None for t in TERMS}

    def prior_ok(term: str, *names: str, what: str = "term") -> bool:
        used = [n for n in names if c.is_prior(n)]
        if used and not use_priors:
            assumptions.append(f"{term}: needs unmeasured constants {used}; {what} omitted (use_priors=False)")
            return False
        if used:
            prior_used.setdefault(term, set()).update(used)
        return True

    # ---- dispatch and launch
    dispatch = c["t_dispatch_us"]
    launch = None if groups is None else groups * c["tg_launch_ns"] * 1e-3
    if groups is None:
        assumptions.append("launch: counters.threadgroups missing")

    # ---- DRAM
    total_lines = 0.0
    line_wait_us = 0.0                       # time a thread waits for the lines it fetches one after the other, beyond the first of each buffer
    in_place = False                         # a buffer the dispatch both reads and writes: the next dispatch reads what this one stored
    bufs = k.get("buffers")
    if isinstance(bufs, dict) and bufs:
        for idx, b in bufs.items():
            lr, lw = _num(b, "lines_read", f"buffers[{idx}]"), _num(b, "lines_written", f"buffers[{idx}]")
            if lr is None or lw is None:
                raise ValueError(f"buffers[{idx}] needs lines_read and lines_written")
            if (_num(b, "read", f"buffers[{idx}]") or 0) > 0 and (_num(b, "write", f"buffers[{idx}]") or 0) > 0:
                in_place = True
            total_lines += lr + lw
            waits = max(0.0, lr / max(threads, 1) - 1.0)
            if waits:
                span = _num(b, "span_lines_read", f"buffers[{idx}]")
                line_wait_us += waits * miss_latency_us(LINE * (lr if span is None else span), c)
        traffic = LINE * total_lines
        lat = c["mem_latency_us"] if total_lines > 0 and prior_ok("dram", "mem_latency_us", what="latency floor") else 0.0
        bd["dram"] = lat + traffic / (bandwidth_gbs(traffic, c) * 1e3)
    else:
        assumptions.append("dram: counters.buffers missing")

    # ---- ALU
    if ops is None:
        assumptions.append("alu: no op counts given (ops=None)")
    else:
        for key in ops:
            if key not in OP_KEYS and key not in EXTRA_OP_KEYS and key != THREAD_KEY:
                raise ValueError(f"unknown op-count key {key!r} (known: {OP_KEYS + EXTRA_OP_KEYS + (THREAD_KEY,)})")
        tmax = ops.get(THREAD_KEY)           # the busiest thread's counts, when the emulator measured them
        if tmax is not None and not isinstance(tmax, dict):
            raise ValueError(f"ops.{THREAD_KEY} must be a dict of counts")
        vals = {key: _num(ops, key, "ops") for key in OP_KEYS}
        if all(v is None for v in vals.values()):
            assumptions.append("alu: op counts contain none of fp32, fp16, int, transcendental")
        else:
            ilp = ops.get("ilp", 1)
            if not isinstance(ilp, (int, float)) or ilp < 1:
                raise ValueError("ops.ilp must be >= 1")
            if "ilp" not in ops:
                assumptions.append("alu: ilp not given; assumed 1 independent chain per thread (an upper bound on ALU time)")
            eq = ((vals["fp32"] or 0) + c["c_fp16"] * (vals["fp16"] or 0) + c["c_conv"] * (vals["conv"] or 0)
                  + c["c_int"] * (vals["int"] or 0) + c["c_trans"] * (vals["transcendental"] or 0))
            if (vals["transcendental"] or 0) and c.is_prior("c_trans"):
                if use_priors:
                    prior_used.setdefault("alu", set()).add("c_trans")
                else:
                    assumptions.append("alu: transcendental ops need the unmeasured c_trans; ALU term omitted")
                    eq = None
            if eq is not None:
                rate = min(c["peak_rate_gops"], ilp * c["chain_rate_gops"])
                tp = eq / (rate * 1e3)
                # serial floor: the dependent steps one thread executes, one latency each; a grid too small to fill the GPU
                # takes this long however little work it has. Independent chains (ilp) overlap their steps, and the loads
                # of one iteration are independent too, so a thread waits once per ilp loads.
                # The thread that takes longest decides, not the mean over the dispatched ones: threads that return at once
                # (a grid rounded up past the data) would lower the mean and with it the prediction.
                if tmax is not None:
                    tv = {key: _num(tmax, key, f"ops.{THREAD_KEY}") for key in OP_KEYS}
                    steps = ((tv["fp32"] or 0) + (tv["fp16"] or 0) + (tv["int"] or 0)
                             + c["c_trans"] * (tv["transcendental"] or 0)) / ilp
                    assumptions.append("alu: serial term from the busiest thread (ops.per_thread_max)")
                else:
                    steps = ((vals["fp32"] or 0) + (vals["fp16"] or 0) + (vals["int"] or 0)
                             + c["c_trans"] * (vals["transcendental"] or 0)) / max(threads, 1) / ilp
                # each thread also waits for every cache line it has to fetch: the unique lines of the dispatch over its threads
                # a load that hits the L1 still takes its load-to-use time, and a thread waits for it once per `lilp` loads
                loads = _num(ops, "loads", "ops")
                thread_loads = _num(tmax, "loads", f"ops.{THREAD_KEY}") if tmax is not None else None
                lilp = ops.get("lilp", ilp)
                if loads is None and thread_loads is None:
                    assumptions.append("alu: no load count in ops; the wait for L1 loads is omitted")
                    lower_alu = True
                load_waits = (thread_loads if thread_loads is not None else (loads or 0.0) / max(threads, 1)) / lilp
                serial = ((steps * c["latency_ns"] * 1e-3 + load_waits * c["l1_ns"] * 1e-3 + line_wait_us)
                          if prior_ok("alu", "latency_ns", "l1_ns", *(MISS_CONSTS if line_wait_us else ())) else 0.0)
                bd["alu"] = max(tp, serial)

    # ---- threadgroup memory, barriers, collectives, atomics (placeholder constants until tgbar jobs are measured)
    tg = k.get("tg_bytes")
    if isinstance(tg, dict) and "read" in tg and "write" in tg and prior_ok("tg_memory", "tg_bw_gbs"):
        bd["tg_memory"] = (_num(tg, "read", "tg_bytes") + _num(tg, "write", "tg_bytes")) / (c["tg_bw_gbs"] * 1e3)
    elif not isinstance(tg, dict):
        assumptions.append("tg_memory: counters.tg_bytes missing")
    nb = _num(k, "barriers")
    if nb is None:
        assumptions.append("barriers: counters.barriers missing")
    elif groups is not None and prior_ok("barriers", "barrier_latency_ns", "tg_concurrency"):
        bd["barriers"] = 0.0 if nb == 0 else nb / max(1.0, min(groups, c["tg_concurrency"])) * c["barrier_latency_ns"] * 1e-3
    nc = _num(k, "simd_collectives")
    sg = _num(k, "simdgroups")
    if nc is None or sg is None:
        assumptions.append("collectives: counters.simd_collectives or simdgroups missing")
    elif prior_ok("collectives", "collective_latency_ns", "simd_concurrency"):
        bd["collectives"] = 0.0 if nc == 0 else nc / max(1.0, min(sg, c["simd_concurrency"])) * c["collective_latency_ns"] * 1e-3
    na = _num(k, "atomics")
    if na is None:
        assumptions.append("atomics: counters.atomics missing")
    elif prior_ok("atomics", "atomic_ns"):
        bd["atomics"] = na * c["atomic_ns"] * 1e-3

    known = {t: v for t, v in bd.items() if v is not None}
    if known:
        body = sum(known.values())
    else:
        body = 0.0
    lower = any(v is None for v in bd.values()) or launch is None or lower_alu
    body_all = body if launch is None else max(body, launch)
    chain = c["chain_us"] if in_place and prior_ok("chain", "chain_us") else 0.0
    total = dispatch + chain + body_all

    contenders = dict(known)
    if chain:
        contenders["chain"] = chain
    if launch is not None:
        contenders["launch"] = launch
    top, top_v = max(contenders.items(), key=lambda kv: kv[1]) if contenders else ("dispatch", 0.0)
    binding = "dispatch" if dispatch >= top_v else top

    known_c = {**known, "chain": chain}
    prior_terms = sorted(t for t in prior_used if t in known_c and known_c[t] > 0.01 * total)
    for t in prior_terms:
        assumptions.append(f"{t}: uses unmeasured placeholder constants {sorted(prior_used[t])}")
    breakdown = {"dispatch": dispatch, "chain": chain, **bd, "launch": launch, "body": body_all if known or launch is not None else None}
    return Prediction(total, breakdown, binding, lower, assumptions, prior_terms)


# ------------------------------------------------------------------------------- command line

def _cmd_show(args) -> int:
    c = Constants.load(args.constants)
    print(f"{c.doc.get('target', '')}\n")
    print(f"{'constant':<22} {'value':>12} {'unit':<8} {'status':<8} provenance")
    for name, e in c.entries.items():
        print(f"{name:<22} {e['value']:>12.5g} {e.get('unit', ''):<8} {e['status']:<8} {e['provenance']}")
    return 0


def predict_job(path, constants: Constants | None = None, use_priors: bool = True, measured: str | None = None):
    """Run the job file with the line and op counters on and predict its GPU time.
    -> (Prediction, report, info) where info holds the job name and, if known, the measured time."""
    from . import cli
    job, rep = cli.run_job(path, ops=True, checks="lines")
    k = dict(rep.counters)
    ops = None
    ilp = lilp = None
    try:                                   # the inputs the emulator cannot measure: independent chains and loads in flight per thread
        from . import timing_calib
        hand = timing_calib.analytic(job)[1]
        ilp, lilp = hand.get("ilp"), hand.get("lilp")
    except (ValueError, KeyError, ImportError, OSError):
        ilp = lilp = None
    if isinstance(k.get("ops"), dict):
        ops = ops_from_counters(k["ops"], ilp, lilp)
    p = predict(k, ops, constants, use_priors=use_priors)
    info = {"job": job.get("name"), "emulator_ok": rep.ok, "ilp": ilp, "ops": k.get("ops"), "measured_us": None}
    if measured:
        from . import timing_calib
        doc = json.loads(Path(measured).read_text())
        info["measured_us"] = timing_calib.run_time(doc, job)
    return p, rep, info


def _cmd_predict(args) -> int:
    if bool(args.report) == bool(args.job):
        print("give a REPORT.json or --job JOB.json", file=sys.stderr)
        return 2
    consts = Constants.load(args.constants)
    info = {}
    if args.job:
        p, rep, info = predict_job(args.job, consts, not args.no_priors, args.measured)
    else:
        report = json.loads(Path(args.report).read_text())
        ops = json.loads(Path(args.ops).read_text()) if args.ops else None
        p = predict(report, ops, consts, use_priors=not args.no_priors)
    if args.json:
        json.dump({**p.to_dict(), **({"job": info} if info else {})}, sys.stdout, indent=1)
        print()
    else:
        print((f"{info['job']}: " if info.get("job") else "") + p.explain())
        if info.get("measured_us") is not None:
            print(f"  measured on the M5 Max: {info['measured_us']:.2f} us; predicted {p.total_us / info['measured_us'] - 1:+.1%}")
        if info.get("ops"):
            o = info["ops"]
            print("  ops per thread: " + ", ".join(f"{k} {v:.4g}" for k, v in (o.get("per_thread") or {}).items() if v))
        for a in p.assumptions:
            print(f"  note: {a}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m metalemu.timing", description=__doc__.split("\n")[0])
    ap.add_argument("--constants", help="constants file (default: metalemu/timing_constants.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show").set_defaults(fn=_cmd_show)
    p = sub.add_parser("predict")
    p.add_argument("report", nargs="?")
    p.add_argument("--job", help="a metal-job/1 file: run it in the emulator (lines + ops) and predict")
    p.add_argument("--measured", help="with --job: a Mac results file (metal-calib or metal_run) to print the measured time from")
    p.add_argument("--ops")
    p.add_argument("--no-priors", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_predict)
    sub.add_parser("fit", help="fit the constants to the calib jobs (options: see metalemu.timing_calib)", add_help=False)
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "fit":
        from . import timing_calib
        return timing_calib.main((["--constants", args.constants] if args.constants else []) + rest)
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
