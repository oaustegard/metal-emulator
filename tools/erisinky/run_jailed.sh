#!/bin/sh
# Run a tools/erisinky script inside the claude-workspace jail against /tmp/jail/erisinky.
#   sh tools/erisinky/run_jailed.sh run_all.py [--only a,b] [--commit HASH]
# The jail runs as nobody with an empty environment and no network, so the emulator's module cache
# and HOME point into the (nobody-owned) output directory.
OUT=/tmp/jail/erisinky-out
mkdir -p $OUT/cache $OUT/home && chown -R nobody:nogroup $OUT
S=$1; shift
exec sh /home/user/claude-workspace/scripts/jail.sh -C /tmp/jail/erisinky \
  -e PYTHONPATH=/home/user/metal-emulator -e METALEMU_CACHE=$OUT/cache -e HOME=$OUT/home \
  -- python3 -B /home/user/metal-emulator/tools/erisinky/$S --src /tmp/jail/erisinky/src --out $OUT "$@"
