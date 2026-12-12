"""Build RESULTS.md from results-checked.json and results-fast.json (run inside the jail, like the drivers)."""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--out", required=True); a = ap.parse_args()
ch = json.load(open(a.out + "/results-checked.json"))
fa = {r["name"]: r for r in json.load(open(a.out + "/results-fast.json"))["results"]}
LASTTG = {"k_mv", "k_ctrl_apply", "k_attn"}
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
        verdict = "correct; emulator false positive (last-threadgroup-done fence idiom), xfail test_last_tg_idiom_reports_no_race"
    else:
        verdict = "UNTRIAGED"
    g, t = r["grid"], r["tg"]
    rows.append(f"| {r['name']} | {r['kernel']} | {g[0]}x{g[1]}x{g[2]} TGs x {t[0]} | {ma:.2e} | {mr:.1e} | {diags} | {verdict} | {c['seconds']*1e3:.1f} | {fa[r['name']]['fast']['seconds']*1e3:.1f} |")
hdr = "| case | kernel | geometry | max abs err | max rel err | diagnostics (checked, all checks on) | verdict | checked ms | fast ms |\n|---|---|---|---|---|---|---|---|---|\n"
print(hdr + "\n".join(rows))
