#!/usr/bin/env python3
"""Public-half vs private-half statistics of every first-party leaderboard draw.

Usage: python scripts/private_half_stats.py            (reads docs/lb_draws.csv)
Groups the scored submissions by configuration (matched on the submission
description) and prints public/private means with n and sd, the deltas of each
configuration against the same-code private series, and the public-private
correlation. Source for the December 2026 postscript of docs/PAPER.md.
"""
import csv, math, pathlib, re, statistics as st
CSV = pathlib.Path(__file__).resolve().parent.parent / "docs" / "lb_draws.csv"
rows = [r for r in csv.DictReader(CSV.open()) if r["public_score"] and r["private_score"]]
for r in rows:
    r["pub"] = float(r["public_score"]); r["pri"] = float(r["private_score"])

GROUPS = [
    ("same-code v16 SJF (kernel v4)",          lambda r: "v16 SJF" in r["description"]),
    ("draw-max baseline+fallback (kernel v1)", lambda r: "draw-max" in r["description"] and "v16" not in r["description"]),
    ("v15 two-epoch TTT recipe",               lambda r: "v15 ep2" in r["description"]),
    ("triple-pass cross-run pooling fork",     lambda r: "triple-pass" in r["description"]),
    ("engine, unmodified (v10-v13)",           lambda r: re.match(r"v1[0123]\b", r["description"]) is not None),
    ("our transformers+peft port (v7, v9)",    lambda r: r["submission_id"] in ("54027281", "55388636")),
    ("port, deep pool (v8)",                   lambda r: r["submission_id"] == "54060681"),
]
def sd(x): return st.stdev(x) if len(x) > 1 else float("nan")
base = [r["pri"] for r in rows if GROUPS[0][1](r)]
bm, bsd = st.mean(base), st.stdev(base)
print(f"scored first-party submissions: {len(rows)}")
print(f"{'configuration':40s} {'n':>3s} {'public':>14s} {'private':>14s} {'priv range':>13s} {'d_priv':>7s} {'z':>5s}")
for name, pred in GROUPS:
    g = [r for r in rows if pred(r)]
    if not g: continue
    pub = [r["pub"] for r in g]; pri = [r["pri"] for r in g]
    d = st.mean(pri) - bm; z = d / (bsd / math.sqrt(len(g)))
    print(f"{name:40s} {len(g):3d} {st.mean(pub):6.2f} ± {sd(pub):4.2f} {st.mean(pri):6.2f} ± {sd(pri):4.2f} {min(pri):6.2f}-{max(pri):5.2f} {d:+7.2f} {z:+5.1f}")
print(f"\nsame-code private series: n={len(base)} mean {bm:.2f} sd {bsd:.2f} median {st.median(base):.2f} range {min(base):.2f}-{max(base):.2f}")
pubs = [r["pub"] for r in rows]; pris = [r["pri"] for r in rows]
mx, my = st.mean(pubs), st.mean(pris)
cov = sum((a - mx) * (b - my) for a, b in zip(pubs, pris)) / len(rows)
print(f"corr(public, private) over all {len(rows)} runs: {cov / (st.pstdev(pubs) * st.pstdev(pris)):.2f}")
sel = {r["submission_id"]: r for r in rows}
for sid in ("57502566", "55611010", "55702077"):
    r = sel[sid]; print(f"{sid} {r['date'][:10]} public {r['pub']:.2f} private {r['pri']:.2f}  {r['description'][:48]}")
best = max(rows, key=lambda r: r["pri"]); print(f"best private run: {best['submission_id']} ({best['pri']:.2f}); best public run: 57502566 (33.06)")

def corr(x, y):
    mx, my = st.mean(x), st.mean(y)
    c = sum((a - mx) * (b - my) for a, b in zip(x, y)) / len(x)
    return c / (st.pstdev(x) * st.pstdev(y))
v16 = [r for r in rows if GROUPS[0][1](r)]
print(f"corr(public, private) within the same-code v16 series (n={len(v16)}): {corr([r['pub'] for r in v16], [r['pri'] for r in v16]):.2f}")
means = []
for name, pred in GROUPS:
    g = [r for r in rows if pred(r)]
    if len(g) >= 2: means.append((name, st.mean(r["pub"] for r in g), st.mean(r["pri"] for r in g)))
print(f"corr across the {len(means)} configuration means (n>=2 each): {corr([m[1] for m in means], [m[2] for m in means]):.2f}")
ep2 = [r["pri"] for r in rows if GROUPS[2][1](r)]
for name, pred in GROUPS[:1] + GROUPS[1:2] + GROUPS[4:5]:
    b = [r["pri"] for r in rows if pred(r)]
    print(f"two-epoch recipe private {st.mean(ep2):.2f} minus {name} {st.mean(b):.2f} = {st.mean(ep2) - st.mean(b):+.2f}")
port = [r["pri"] for r in rows if GROUPS[5][1](r)]
print(f"engine effect on the private half: same-code {bm:.2f} minus port {st.mean(port):.2f} = {bm - st.mean(port):+.2f} (port n={len(port)})")
