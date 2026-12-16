#!/usr/bin/env python3
"""Centring of the left rows 1..4 (Computation 'centring' of Appendix C; Theorem 'centring').

Signed first-order sums c rhat_j(y), j = 1..4, redone with the signed per-entry section enclosures (u-pieces of width 2e-5 inside
u <= 5e-4: coarse enclosure intersected with the fine one where it exists) in place of the limit tables:
  c rhat_j(y) in sum_k sigma_k 2 [cth_lo_k, cth_hi_k] (I_jk - delta_jk)  +-  (absolute rest: second order + far, from the left layer rows),
  sigma_k = (-1)^(k-1); cth: two-sided values for k = 1..5, 10, 20 (Computation 'node offsets', Appendix A), else
  [(1998/1999) k^2 (2 - 0.8243 k^2/1999), 2.0043 k^2 + E(k)];
  c|delta| <= (1/2)|N^-1| c|rhat_{1..4}|,  rooms c theta_k^lo - c|delta_k|,
  middle-row centring 2(0.065974 c|d1| + sum_{k=2..4} 1.03235 (1/(2k^2 0.99999) + 1/681.8) c|dk|).
Run first with the limit tables (data/inputs.json), then with the signed section enclosures (data/pieces/) and the matrix bound |N^-1| of
Appendix B.
Arithmetic: python-flint balls (128 bits); float64 outward-rounded interval hulls of the pieces.
Usage: python3 centring.py        (writes output/cent454.json; prints three lines: tables, section enclosures + |N^-1|, section
  enclosures + table |N^-1|)
Prints: signed first-order sums, c|rhat| (rounded up at the 5th decimal), c|delta| and the middle centring (rounded up at the 4th),
  rooms (rounded down at the 4th).
"""
import pickle, json, math, os


def up(x, d):
    """x rounded up at the d-th decimal (outward for an upper bound; the 1e-12 relative pad covers float rounding of x)"""
    return math.ceil(x * 10 ** d * (1 + 1e-12)) / 10 ** d


def dn(x, d):
    """x rounded down at the d-th decimal (for a lower bound)"""
    return math.floor(x * 10 ** d * (1 - 1e-12)) / 10 ** d


from flint import arb, ctx
ctx.prec = 128
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "data", "pieces") + os.sep
d = json.load(open(os.path.join(HERE, "data", "inputs.json")))
K = 20; u0 = 1.0 / 2000
def ball(t):
    (m, e), (rm, re_) = t
    return arb(m) * arb(2) ** e + arb(0, 1) * (arb(rm) * arb(2) ** re_)
def iv(lo, hi): return arb((lo + hi) / 2) + arb(0, 1) * arb((hi - lo) / 2 * (1 + 1e-12) + 1e-300)
def isect(a, b):
    lo = max(float(a.lower()), float(b.lower())); hi = min(float(a.upper()), float(b.upper()))
    assert lo <= hi
    return iv(math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf))
E2 = lambda k: 4.0386 / (1 - 3.01232 / (k * k))
printed = {1: (14.527, 14.621), 2: (23.906, 24.066), 3: (23.868, 24.109), 4: (36.612, 37.044), 5: (53.882, 54.699), 10: (195.297, 204.594), 20: (669.325, 805.789)}
cth = {}
for k in range(1, K + 1):
    if k in printed: cth[k] = printed[k]
    else: cth[k] = ((1998 / 1999) * k * k * (2 - 0.8243 * k * k / 1999) * (1 - 1e-12), (2.0043 * k * k + E2(k)) * (1 + 1e-12))
rest = [2.8977, 4.7212, 3.8611, 5.8614]
sig = {k: (1 if k % 2 == 1 else -1) for k in range(1, K + 1)}
def signed_sum(Ientry):
    """Ientry(j,k) -> arb enclosure of I_jk - delta_jk ; returns c rhat_j enclosures j = 1..4"""
    out = []
    for j in range(1, 5):
        s = arb(0)
        for k in range(1, K + 1):
            s += sig[k] * 2 * iv(*cth[k]) * Ientry(j, k)
        out.append(s)
    return out
def finish(tag, sums_list, Ninv):
    lo = [min(float(s[j].lower()) for s in sums_list) for j in range(4)]; hi = [max(float(s[j].upper()) for s in sums_list) for j in range(4)]
    rh = [max(abs(lo[j] - rest[j]), abs(hi[j] + rest[j])) for j in range(4)]
    cdel = [0.5 * sum(Ninv[i][l] * rh[l] for l in range(4)) for i in range(4)]
    rooms = [cth[k][0] - cdel[k - 1] for k in range(1, 5)]
    cm = 2 * (0.065974 * cdel[0] + sum(1.03235 * (1 / (2 * k * k * 0.99999) + 1 / 681.8) * cdel[k - 1] for k in range(2, 5)))
    print("%s: signed first-order sums %s ; c|rhat| <= %s ; c|delta| <= %s ; rooms %s ; middle centring %s" % (
        tag, ["[%.4f, %.4f]" % (lo[j], hi[j]) for j in range(4)], [up(x, 5) for x in rh], [up(x, 4) for x in cdel], [dn(x, 4) for x in rooms], up(cm, 4)))
    return cdel, rooms, cm
# (1) tables: I_inf - delta +- eps
def tab_entry(j, k):
    t, e = d["EL"][j - 1][k - 1]; epsv = u0 * e if t == "uE" else e
    return arb(d["IL"][j - 1][k - 1][0] - (1 if j == k else 0)) + arb(0, 1) * arb(epsv)
Ninv_tab = d["Ninv"]
finish("TABLES (validation against the limit tables; c|rhat| 5.9361 8.4870 6.5869 10.0130, c|delta| 10.3318 7.7646 4.9855 6.4998, room 4.1955 in the earlier version)", [signed_sum(tab_entry)], Ninv_tab)
# (2) signed section enclosures, per u-piece of width 2e-5 inside [0, 5e-4]
coarse = [pickle.load(open(B + "coarse-c%d.pkl" % i, "rb")) for i in range(5)]
fine = [pickle.load(open(B + "fine-f%d.pkl" % i, "rb")) for i in range(25)]
Ninv454 = [[2.01248, 0.54204, 0.0827, 0.02383], [0.99468, 0.8176, 0.11498, 0.02941], [0.21393, 0.10783, 1.0248, 0.04915], [0.16102, 0.07577, 0.11399, 1.02899]]
sums = []
for f in range(25):
    def e454(j, k, f=f):
        b = ball(coarse[f // 5][(j, k)])
        if (j, k) in fine[f]: b = isect(b, ball(fine[f][(j, k)]))
        return b - (1 if j == k else 0)
    sums.append(signed_sum(e454))
res = finish("SECTION enclosures + |N^-1| of Appendix B", sums, Ninv454)
res2 = finish("SECTION enclosures + |N^-1| from the limit tables", sums, Ninv_tab)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
json.dump(dict(cdel=res[0], rooms=res[1], cmid=res[2]), open(os.path.join(HERE, "output", "cent454.json"), "w"))
