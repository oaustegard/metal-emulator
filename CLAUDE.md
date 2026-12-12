# metal-emulator

Runs Metal Shading Language (MSL) compute kernels on a Linux CPU, reports races,
out-of-bounds access and barrier divergence, and predicts their runtime on an
Apple M5 Max. The target workload is erisinky (`djkz/erisinky`), an inference
engine with 431 Metal kernels. `docs/DESIGN.md` is the contract between the
work packages that build the emulator: read it before changing an interface,
and edit it in the same commit as the interface.

Status: under construction. The design, `runtime/include/msl/rt.h` and
`runtime/src/detect.h` exist; the packages listed in DESIGN.md are being built.

- Needs clang++ 18 (x86-64 or arm64 Linux), `llvm-symbolizer`, Python 3.10+
  with numpy and pytest. Python builds the runtime library and kernel modules
  on first use and caches them under `~/.cache/metalemu`.
- Tests: `python3 -m pytest -q` (add `-m "not slow"` for the quick set). Tests
  marked `erisinky` need a jailed erisinky checkout named by `METALEMU_ERISINKY`.
- Commit straight to `main` as `git -c user.email=oskar@austegard.com -c
  user.name='Oskar Austegard' commit`.
- erisinky is third-party code. Compile and run its kernels only inside the
  jail script of `oaustegard/claude-workspace` (no network, runs as `nobody`),
  from a copy under `/tmp/jail/` owned by `nobody`:
  `sh /home/user/claude-workspace/scripts/jail.sh -C /tmp/jail/erisinky -e PYTHONPATH=/home/user/metal-emulator -- python3 ...`.
  Read what a jailed run wrote before committing anything derived from it.
- Behaviour and timing are checked against a real M5 Max. `validation/` holds
  job files (a kernel, its dispatch and its input buffers) that run both here
  and on the Mac through `validation/mac/metal_run.swift`; Oskar's Claude Code
  session on that Mac runs them and commits the results.
