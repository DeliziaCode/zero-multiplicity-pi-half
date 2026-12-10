#!/usr/bin/env python3
"""First-order part of the right residuals from the per-entry section enclosures (Computation 'right residual table', Appendix C).

Merges the two files output/right454-0-50.json and output/right454-50-100.json of right_pieces.py, compares them with the limit-table
entries Ub'_mp = |I'_inf - delta| + u0 E' (data/inputs.json, u0 = 1/2000), and recomputes the first-order part of Theorem 'right layer rows',
  sum_p 2 Th'_p U'_mp,   Th'_p = min(box value printed by the right layer-row program for p in {1..5, 10, 20}, 2.0043 p^2 + 0.0052),
c r'_m(section) = c r'_m(table) - (printed first-order, tables) + (first-order with the section enclosures).
Input: ../layer-right-rows/output/layer_right-2000-200-5000-16.txt.
Arithmetic: double precision on printed upper bounds (outward rounding of each printed decimal is done in the least-fixed-point inputs).
Usage: python3 right_merge.py        (writes output/rsub454.json with keys U (entry -> upper bound) and crr454 (m -> c r'_m))
Prints: the ratios section/table and, for m in {1,2,3,10,20}, the first-order sums and c r'_m before and after.
"""
import json, re, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data", "inputs.json")))
U = {}; H = {}
for f in ("right454-0-50.json", "right454-50-100.json"):
    z = json.load(open(os.path.join(HERE, "output", f)))
    for k, v in z["U"].items(): U[k] = max(U.get(k, 0.0), v)
    for k, v in z["H"].items():
        o = H.get(k, [1e300, -1e300]); H[k] = [min(o[0], v[0]), max(o[1], v[1])]
u0 = 1.0 / 2000
tab = {(m, p): d["IR"][m - 1][p - 1][1] + u0 * d["ER"][m - 1][p - 1] for m in range(1, 21) for p in range(1, 21)}
rat = sorted(((U["%d,%d" % k] / tab[k], k) for k in tab), reverse=True)
print("right U454/Ub_table: max %.3f at %s ; min %.3f ; entries > 1: %d of 400" % (rat[0][0], rat[0][1], rat[-1][0], sum(1 for r in rat if r[0] > 1)))
print("   largest ratios:", [(round(r, 3), k) for r, k in rat[:6]])
rt = open(os.path.join(HERE, "..", "layer-right-rows", "output", "layer_right-2000-200-5000-16.txt")).read()
first = {int(a): float(b) for a, b in re.findall(r"m=\s*(\d+) K_R<=[\d.]+\s+section first ([\d.]+)", rt)}
box = {int(a): float(c) for a, b, c in re.findall(r"(\d+):\[([\d.]+),([\d.]+)\]", [l for l in rt.split("\n") if l.startswith("right box")][0])}
Th = {p: min(box.get(p, 1e9), 2.0043 * p * p + 0.0052) for p in range(1, 21)}
out = {}
for m in range(1, 21):
    f_tab = sum(2 * Th[p] * tab[(m, p)] for p in range(1, 21)); f454 = sum(2 * Th[p] * U["%d,%d" % (m, p)] for p in range(1, 21))
    out[m] = d["RFAR"][str(m)][0] - first[m] + f454
    if m in (1, 2, 3, 10, 20):
        print("m=%2d first-order: printed %.3f, own Th with tables %.3f, with 454 entries %.3f ; c r'_m %.3f -> %.3f" % (m, first[m], f_tab, f454, d["RFAR"][str(m)][0], out[m]))
json.dump(dict(U=U, crr454=out), open(os.path.join(HERE, "output", "rsub454.json"), "w"))
