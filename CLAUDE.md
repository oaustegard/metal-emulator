# metal-emulator

Runs MSL compute kernels on a Linux CPU, reports races, out-of-bounds access and
barrier divergence, and predicts M5 Max runtime. `docs/DESIGN.md` is the
contract: read it before changing an interface, and edit it with the interface.

- Tests: `python3 -m pytest -q` (add `-m "not slow"` for the quick set).
- Commit straight to `main` as `git -c user.email=oskar@austegard.com -c
  user.name='Oskar Austegard' commit`.
- erisinky (`djkz/erisinky`) is third-party code. Compile and run its kernels
  only inside claude-workspace's `scripts/jail.sh`, from a copy under
  `/tmp/jail/`, and read what a jailed run wrote before committing anything
  derived from it.
- Ground truth for behaviour and timing is the Mac: `validation/mac/` runs the
  same job files on Metal.
