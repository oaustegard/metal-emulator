"""Print the RESULTS.md tables from results-{checked,fast}-{decode,batch}.json (run inside the jail, like the drivers).

    python3 make_results.py --out /tmp/jail/erisinky-out [--unit decode|batch]
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--src")
ap.add_argument("--out", required=True)
ap.add_argument("--unit", default="decode", choices=("decode", "batch"))
a = ap.parse_args()
ch = json.load(open(f"{a.out}/results-checked-{a.unit}.json"))
fa = {r["name"]: r for r in json.load(open(f"{a.out}/results-fast-{a.unit}.json"))["results"]}
LASTTG = {"k_mv", "k_ctrl_apply", "k_attn"}
MAC = {"wo_post_bf16_Kragged_B17", "gemm_sg4_2seg_T19"}
rows = []
for r in ch["results"]:
    c = r["checked"]
    ma = max(x["max_abs"] for x in c["compare"])
    mr = max(x["max_rel"] for x in c["compare"])
    bad = sum(x["bad"] for x in c["compare"])
    diags = "; ".join(f"{d['kind']}/{d['class']}/{d['hazard']} {d['space']} L{d['line']} x{d['count']}" for d in c["diagnostics"]) or "none"
    if bad:
        verdict = "MISMATCH"
    elif not c["diagnostics"]:
        verdict = "correct, clean"
    elif r["kernel"] in LASTTG and all(d["kind"] == "race" and d["class"] == "cross-threadgroup" for d in c["diagnostics"]):
        verdict = "correct; emulator false positive (last-threadgroup-done idiom), xfail test_last_tg_multithread_reports_no_race"
    else:
        verdict = "UNTRIAGED"
    if r["name"] in MAC and verdict.startswith("correct"):
        verdict += "; Mac decides (K edge)"
    if r["name"].startswith("attn_prefix") and verdict.startswith("correct"):
        verdict += "; run with the misaligned float4 store scalarised (emulator issue, xfail test_float4_store_at_8_byte_alignment)"
    g, t = r["grid"], r["tg"]
    f = fa[r["name"]]["fast"]
    rows.append(f"| {r['name']} | {r['kernel']} | {g[0]}x{g[1]}x{g[2]} TGs x {t[0]} | {ma:.2e} | {mr:.1e} | {diags} | {verdict} | "
                f"{c['seconds']*1e3:.1f} / {c['warm_seconds']*1e3:.1f} | {f['seconds']*1e3:.1f} / {f['warm_seconds']*1e3:.1f} |")
hdr = ("| case | kernel | geometry | max abs err | max rel err | diagnostics (checked, all checks on) | verdict | checked ms first / warm | fast ms first / warm |\n"
       "|---|---|---|---|---|---|---|---|---|\n")
print(hdr + "\n".join(rows))
