#!/usr/bin/env python3
"""Right-section bound (Computation 'sections' (c), Appendix B): merge the per-entry enclosures of right_pieces.py (u <= 5e-4),
compare with the table entries Ub' = |I'_inf - delta| + u0 E' (limit tables, data/section_inputs.json), and recompute the
section-dependent first-order part sum_p 2 Th'_p U'_mp of the right row bound (right layer rows, Appendix A) with
Th'_p = min(box value printed in ../layer-right-rows/output, 2.0043 p^2 + 0.0052) (Lemma 'node shift'(b)).
Usage: python3 right_section_merge.py      (reads output/right_pieces-0-50.json and -50-100.json)
Prints the comparison lines (the recorded output) and writes output/rsub.json (U = merged entry bounds, crr = new row bounds).
"""
import json, re, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "shared", "data", "section_inputs.json")))
U = {}; H = {}
for f in ("right_pieces-0-50.json", "right_pieces-50-100.json"):
    z = json.load(open(os.path.join(HERE, "output", f)))
    for k, v in z["U"].items(): U[k] = max(U.get(k, 0.0), v)
    for k, v in z["H"].items():
        o = H.get(k, [1e300, -1e300]); H[k] = [min(o[0], v[0]), max(o[1], v[1])]
u0 = 1.0 / 2000
tab = {(m, p): d["IR"][m - 1][p - 1][1] + u0 * d["ER"][m - 1][p - 1] for m in range(1, 21) for p in range(1, 21)}
rat = sorted(((U["%d,%d" % k] / tab[k], k) for k in tab), reverse=True)
print("right U/Ub_table: max %.3f at %s ; min %.3f ; entries > 1: %d of 400" % (rat[0][0], rat[0][1], rat[-1][0], sum(1 for r in rat if r[0] > 1)))
print("   largest ratios:", [(round(r, 3), k) for r, k in rat[:6]])
rt = open(os.path.join(HERE, "..", "layer-right-rows", "output", "layer_right-2000-200-5000-16.txt")).read()
first = {int(a): float(b) for a, b in re.findall(r"m=\s*(\d+) K_R<=[\d.]+\s+section first ([\d.]+)", rt)}
box = {int(a): float(c) for a, b, c in re.findall(r"(\d+):\[([\d.]+),([\d.]+)\]", [l for l in rt.split("\n") if "c(1-theta_p) in:" in l][0])}
Th = {p: min(box.get(p, 1e9), 2.0043 * p * p + 0.0052) for p in range(1, 21)}
out = {}
for m in range(1, 21):
    f_tab = sum(2 * Th[p] * tab[(m, p)] for p in range(1, 21)); fnew = sum(2 * Th[p] * U["%d,%d" % (m, p)] for p in range(1, 21))
    out[m] = d["RFAR"][str(m)][0] - first[m] + fnew
    if m in (1, 2, 3, 10, 20):
        print("m=%2d first-order: printed %.3f, own Th with tables %.3f, with new entries %.3f ; c r'_m %.3f -> %.3f" % (m, first[m], f_tab, fnew, d["RFAR"][str(m)][0], out[m]))
json.dump(dict(U=U, crr=out), open(os.path.join(HERE, "output", "rsub.json"), "w"))
