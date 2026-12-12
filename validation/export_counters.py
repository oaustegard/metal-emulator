"""Keep the counters of an emulator run of the calib jobs, so the timing fit is reproducible without rerunning them.

    python3 validation/run_emulator.py --ops --out DIR validation/jobs/calib      # about 10 minutes
    python3 validation/export_counters.py DIR validation/data/calib-counters
    python3 -m metalemu.timing fit --counters validation/data/calib-counters --write --report validation/README.md

Copies <job>/report.json reduced to kernel, ok and counters (no diagnostics, no output buffers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    src, dst = Path(a[0]), Path(a[1])
    n = 0
    for f in sorted(src.glob("*/report.json")):
        d = json.loads(f.read_text())
        if "ops" not in d["counters"]:
            print(f"warning: {f.parent.name} has no counters.ops (was run_emulator.py run with --ops?)", file=sys.stderr)
        out = dst / f.parent.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps({"kernel": d["kernel"], "ok": d["ok"], "counters": d["counters"]}, indent=1) + "\n")
        n += 1
    print(f"exported {n} reports to {dst}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
