# Running the validation jobs on the Mac

For the Claude Code session on Oskar's M5 Max (macOS 15+, Apple silicon, Xcode command line tools). Nothing here needs network
access. The repo is `metal-emulator`; paths below are relative to its root.

## What to run

    cd validation/mac
    swiftc -O metal_run.swift -o metal_run
    ./metal_run --selftest                      # must print 0 failures; generators and sha256 agree with Python
    cd ../..
    D=validation/results/$(date +%F)-m5max
    ./validation/mac/metal_run --out $D validation/jobs

`validation/jobs` is the batch of all 79 jobs (calib 38, sweep 41). It takes a few minutes and needs the GPU to itself:
close other GPU-heavy apps. If the experiments repo is checked out, take its lease:
`python3 -m _lib.gpulease run --exclusive --name metal-emu -- ./validation/mac/metal_run --out $D validation/jobs`.

A job that fails to compile, build a pipeline or run is recorded (compiler text verbatim) and the batch goes on. Exit status 0 means every
job is ok, 3 means some failed (the results are still complete), anything else is a tool problem: report the message.

Optional, in this order, each into its own directory:

    ./validation/mac/metal_run --safe-math --out $D-safe validation/jobs        # math mode comparison
    MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 ./validation/mac/metal_run --no-timing --out $D-validation validation/jobs/calib

Other options: `--list`, `--only a,b`, `--dry-run` (writes buffer hashes only, no GPU use).

## What to commit back

Under `validation/results/<date>-m5max/`: `results.json` and every `<job>/<buffer>.bin`. Do not commit the `metal_run` binary.
Commit to main with the message "Mac results <date> m5max"; add the optional directories the same way.

## Then, still on the Mac

    python3 validation/compare.py $D validation/jobs/calib/reference.json     # expect 0 fail
    python3 -m metalemu.timing fit --runs $D/results.json

and paste both outputs, and `results.json`'s `device` field, into the reply.

## Without a Mac

`sh validation/mac/check.sh /path/to/swiftc` type-checks the tool against `stub/Metal.swift`, links it, runs `--selftest`, compares its generated buffers with
Python's and runs the fixture batch on the stub's fake device. The stub runs no kernel; the fake device exists only to test error recording.
