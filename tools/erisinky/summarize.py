import argparse, json, sys
ap = argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--out", required=True); a = ap.parse_args()
d = json.load(open(a.out + "/results-checked.json"))
for r in d["results"]:
    c = r["checked"]
    print(r["name"], round(c["seconds"], 3), [(x["label"][:14], "%.2e" % x["max_abs"], "%.1e" % x["max_rel"], "%.2g" % x.get("scale", 0)) for x in c["compare"]][:4])
    for g in c["diagnostics"]:
        print("   ", {k: v for k, v in g.items() if v is not None})
