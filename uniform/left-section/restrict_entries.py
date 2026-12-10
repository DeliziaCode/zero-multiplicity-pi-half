#!/usr/bin/env python3
"""Left-section entry bounds on u <= 1/2000 (Computation 'sections' (a), Appendix B).
Reads the section pieces (coarse: u in [i e-4, (i+1) e-4], i = 0..4; fine: u in [i 2e-5, (i+1) 2e-5], i = 0..24, i.e. u <= 5e-4,
every c >= 1998), takes per entry (j,k) the maximum over the 25 fine u-pieces of the upper end of |I_jk - delta_jk| (coarse and
fine enclosure intersected where both exist; upward-rounded float), compares with the table entries Ub = |I_inf - delta| + eps of
the limit tables (data/section_inputs.json), and recomputes the section-dependent first-order part (sum_k 2 Th_k U_jk) of the
left row bound of the left layer rows (Appendix A) with the new entries (row bounds read from ../layer-left-rows/output).
Usage: python3 restrict_entries.py [piecesdir]      (default: output/pieces)
Prints the comparison lines (this is the recorded output) and writes output/Usec.json (entry -> upper bound, key 'j,k').
"""
import pickle, json, math, re, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
from flint import arb, ctx
ctx.prec = 128
B = sys.argv[1].rstrip("/") + "/" if len(sys.argv) > 1 else os.path.join(HERE, "output", "pieces") + "/"
def ball(t):
    (m, e), (rm, re_) = t
    return arb(m) * arb(2) ** e + arb(0, 1) * (arb(rm) * arb(2) ** re_)
d = json.load(open(os.path.join(HERE, "..", "shared", "data", "section_inputs.json")))
K = 20; u0 = 1.0 / 2000
coarse = [pickle.load(open(B + "coarse-c%d.pkl" % i, "rb")) for i in range(5)]      # u in [i e-4, (i+1) e-4], i = 0..4  -> u <= 5e-4
fine = [pickle.load(open(B + "fine-f%d.pkl" % i, "rb")) for i in range(25)]         # u in [i 2e-5, (i+1) 2e-5]
def up(x): return math.nextafter(float(x.abs_upper()), math.inf)
U = {}
for j in range(1, K + 1):
    for k in range(1, K + 1):
        dl = 1 if j == k else 0
        best = 0.0
        if (j, k) in fine[0]:
            for f in range(25):
                a = ball(fine[f][(j, k)]) - dl; b = ball(coarse[f // 5][(j, k)]) - dl
                best = max(best, min(up(a), up(b)))
        else:
            for i in range(5):
                best = max(best, up(ball(coarse[i][(j, k)]) - dl))
        U[(j, k)] = best
def ub_tab(j, k):
    lo = d["IL"][j - 1][k - 1][1]; t, e = d["EL"][j - 1][k - 1]
    return lo + (u0 * e if t == "uE" else e)
# consistency: the centres must agree with the limit (sign convention)
mx = max(abs(float(ball(coarse[0][(j, k)]).mid()) - d["IL"][j - 1][k - 1][0]) for j in range(1, K + 1) for k in range(1, K + 1))
print("max |centre(u in [0,1e-4]) - I_inf| = %.4f (same sign convention)" % mx)
rat = sorted(((U[(j, k)] / ub_tab(j, k), (j, k)) for j in range(1, K + 1) for k in range(1, K + 1)), reverse=True)
print("Usec/Ub_table: max %.3f at %s ; min %.3f ; entries with ratio > 1: %d of 400" % (rat[0][0], rat[0][1], rat[-1][0], sum(1 for r in rat if r[0] > 1)))
print("4x4 block Usec:", [[round(U[(j, k)], 4) for k in range(1, 5)] for j in range(1, 5)])
print("4x4 block Ub table:", [[round(ub_tab(j, k), 4) for k in range(1, 5)] for j in range(1, 5)])
# first-order part of the left row bound: sum_k 2 Th_k U_jk, Th_1 = 14.6553, Th_k = 2.0043 k^2 + E(k)
E2 = lambda k: 4.0386 / (1 - 3.01232 / (k * k))
Th = {1: 14.6553}; Th.update({k: 2.0043 * k * k + E2(k) for k in range(2, K + 1)})
rl = open(os.path.join(HERE, "..", "layer-left-rows", "output", "layer_left-2000-450-16.txt")).read()
first = {int(a): float(b) for a, b in re.findall(r"j=\s*(\d+) K<=[\d.]+\s+c r_j <= [\d.]+\s+\[section first-order ([\d.]+)", rl)}
crj = {int(a): float(b) for a, b in re.findall(r"j=\s*(\d+) K<=[\d.]+\s+c r_j <= ([\d.]+)", rl)}
for j in (1, 2, 5, 10, 20):
    f_tab = sum(2 * Th[k] * ub_tab(j, k) for k in range(1, K + 1)); fnew = sum(2 * Th[k] * U[(j, k)] for k in range(1, K + 1))
    print("row %2d: first-order with table Ub %.3f (printed %.3f) ; with Usec %.3f ; c r_j %.2f -> %.2f" % (j, f_tab, first[j], fnew, crj[j], crj[j] - first[j] + fnew))
json.dump({"%d,%d" % k: v for k, v in U.items()}, open(os.path.join(HERE, "output", "Usec.json"), "w"))
