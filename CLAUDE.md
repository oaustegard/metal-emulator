# metal-emulator

Runs Metal Shading Language (MSL) compute kernels on a Linux CPU, reports races,
out-of-bounds access and barrier divergence, and predicts their runtime on an
Apple M5 Max. The target workload is erisinky (`djkz/erisinky`), an inference
engine with 431 Metal kernels. `docs/DESIGN.md` is the contract between the
work packages (the table in its "Work packages" section) that build the
emulator: read it before changing an interface, and edit it in the same commit
as the interface. "Oskar" is the repo owner; "here" is this Linux container.

Status: the vector, math, matrix, tensor and `simdgroup_matrix` headers, the
MSL-to-C++ rewriter and build driver, the fiber scheduler, host API and CLI,
the detectors, the Mac job runner with its job sets, and the timing model
are built, and all 431 erisinky kernels compile. 23 erisinky decode-path
dispatches run in the jail and match NumPy. The emulator is tested on x86-64
Linux; the aarch64 context switch is untested.

Quick start:

    python3 -m metalemu.cli check kernels.metal      # rewrite, compile, list diagnostics

```python
import numpy as np, metalemu as me
params = np.array([(1024, 2.0)], dtype=[("n", "<u4"), ("scale", "<f4")])[0]
lib = me.compile("kernels.metal", flavour="checked")
x = me.Buffer.from_numpy(np.arange(1024, dtype=np.float32))
y = me.Buffer.zeros(1024 * 4)
r = lib.dispatch("scale", threads=(1024, 1, 1), threadgroup=(256, 1, 1),
                 buffers={0: x, 1: y, 2: me.bytes_of(params)})
print(r.ok, r.diagnostics, r.counters)
```

- Needs clang++ 18 (x86-64 Linux; arm64 is untested), `llvm-symbolizer`, Python 3.10+
  with numpy and pytest. Python builds the runtime library and kernel modules
  on first use and caches them under `~/.cache/metalemu`.
- Tests: `python3 -m pytest -q` (add `-m "not slow"` for the quick set). Tests
  marked `erisinky` need a jailed erisinky checkout named by `METALEMU_ERISINKY`.
- Commit straight to `main` as `git -c user.email=oskar@austegard.com -c
  user.name='Oskar Austegard' commit`.
- erisinky is third-party code. Compile and run its kernels only inside the
  jail script of `oaustegard/claude-workspace` (no network, runs as `nobody`),
  from a copy under `/tmp/jail/`. Get the copy by cloning `djkz/erisinky` at the
  commit named in `tools/erisinky/RESULTS.md` into `/tmp/jail/erisinky` and running
  `chown -R nobody:nogroup /tmp/jail/erisinky`. `tools/erisinky/run_jailed.sh`
  wraps the call: `sh tools/erisinky/run_jailed.sh run_all.py`. The raw form is
  `sh /home/user/claude-workspace/scripts/jail.sh -C /tmp/jail/erisinky -e PYTHONPATH=/home/user/metal-emulator -- python3 ...`
  (`-C` is the directory the jail runs in, `-e NAME=VALUE` sets an environment
  variable inside it).
  Read what a jailed run wrote before committing anything derived from it.
- Behaviour and timing are checked against a real M5 Max. `validation/` holds
  job files (a kernel, its dispatch and its input buffers) that run both here
  and on the Mac through `validation/mac/metal_run.swift`; Oskar's Claude Code
  session on his M5 Max Mac runs them and commits the results.
  `validation/README.md` has the job format and the timing model.
