#!/usr/bin/env python3
"""Least fixed point of the row-wise map of Appendix D (Definition 'the row-wise map'; Computation 'least fixed point in exact rational
arithmetic'), every input in the form Appendices B and C prove.

Inputs: the section entries U (data/U454.json) and UR (../right-residuals/output/rsub454.json), the neighbour entries NB, the matrix bound |N^-1| of
Appendix B (written into the program), the residuals C_j of the left rows (../layer-left-rows output + the section first-order part + centring),
C'_m of the right rows (output/lfp-inputs.json of lfp_inputs.py), the far terms, q_mid, Lambda_f = LAMF01 * 1.3, sigma_0 = 0.2279 + diag + 0.0228,
Schur constant 0.33, right tail factor 2.2, the extra term 0.002 m^{5/4} X.  (Variant of the map with the neighbour entries NB + 1e-5, the
end-region factor 26/15 / 1.8007 divided by 1998 without Lambda_f, the right sliver from Appendix B, the right centring constant and the
diagonal 0.0065 of Computation 'diagonal'; outward repair of every printed decimal input.)
Method: monotone iteration from 0 in float64, then xbar = (1+1e-9) x, every input inflated by 1e-12 relative (+1e-15 on section entries);
F(xbar) <= xbar is VERIFIED IN EXACT RATIONAL ARITHMETIC (fractions.Fraction), and the two lumping inequalities L1, L2 are checked at xbar.
Usage: python3 lfp.py LAMF01 QMID [sigma0_diag [CENT_JSON RSUB_JSON RENVL INPUTS_JSON]]      (the note's run: 1.0287 3.026624 0.0065; ../centring/output/cent454.json,
  ../right-residuals/output/rsub454.json, ../layer-left-rows/output/layer_left-2000-450-16.txt, output/lfp-inputs.json are the defaults; run lfp_inputs.py first)
Prints: 'EXACT post-fixed-point check F(xbar) <= xbar: True', X_far, the walls and rooms, s_j, t_m, the ratios, the lumping checks.
"""
import sys, json, math, re, os
from fractions import Fraction as Fr
LAM01 = float(sys.argv[1]); QMID = float(sys.argv[2]); DIAG = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0065
HERE = os.path.dirname(os.path.abspath(__file__))
A = lambda i, default: sys.argv[i] if len(sys.argv) > i else os.path.join(HERE, *default)
CENT = A(4, ("..", "centring", "output", "cent454.json"))
RSUB = A(5, ("..", "right-residuals", "output", "rsub454.json"))
RENVL = A(6, ("..", "layer-left-rows", "output", "layer_left-2000-450-16.txt"))
g = json.load(open(A(7, ("output", "lfp-inputs.json"))))
DIR = "inputs: " + os.path.relpath(CENT, HERE) + " " + os.path.relpath(RSUB, HERE)
K = 20; cmin = 1998
L23 = 23.0; Lcap = math.sqrt(cmin) / 2 + 1
INF = 1 + 1e-12
q = 1.25
LAMF = LAM01 * 1.3
# left section, |N^-1| of Appendix B
UL = {tuple(int(x) for x in k.split(",")): v * INF + 1e-15 for k, v in json.load(open(os.path.join(HERE, "data", "U454.json"))).items()}
Ninv = [[x * INF for x in r_] for r_ in [[2.01248, 0.54204, 0.0827, 0.02383], [0.99468, 0.8176, 0.11498, 0.02941], [0.21393, 0.10783, 1.0248, 0.04915], [0.16102, 0.07577, 0.11399, 1.02899]]]
# left residuals C_j = c r_j + c|cen_j| (first-order part from the section enclosures) + outward slack
E2 = lambda p: 4.0386 / (1 - 3.01232 / (p * p))
Th = {1: 14.6553}; Th.update({k: 2.0043 * k * k + E2(k) for k in range(2, K + 1)})
rl = open(RENVL).read()
first = {int(a): float(b) for a, b in re.findall(r"j=\s*(\d+) K<=[\d.]+\s+c r_j <= [\d.]+\s+\[section first-order ([\d.]+)", rl)}
crj = {int(a): float(b) for a, b in re.findall(r"j=\s*(\d+) K<=[\d.]+\s+c r_j <= ([\d.]+)", rl)}
c4 = json.load(open(CENT))
cdel = [x + 1e-4 for x in c4["cdel"]]
rooms = [x - 1e-3 for x in c4["rooms"]]
CEN = {j: (crj[j] - first[j] + sum(2 * Th[k] * UL[(j, k)] for k in range(1, K + 1)) + 2 * sum(UL[(j, k)] * cdel[k - 1] for k in range(1, 5)) + g["CEN_slack"]) * INF for j in range(5, K + 1)}
# right section with NB (+1e-5), right residuals
rs = json.load(open(RSUB))
UR = {}
for m in range(1, K + 1):
    for p in range(1, K + 1):
        e = rs["U"]["%d,%d" % (m, p)] * INF + 1e-15
        if p in (1, 2):
            e = max(e, g["NB"]["%d,%d" % (m, p)] * INF)
        UR[(m, p)] = e
qt_r = {m: (g["crr"][str(m)] + g["CENR"]) / 2 * INF for m in range(1, K + 1)}
# far terms
F12 = {j: g["F12"][str(j)] * INF for j in range(1, K + 1)}
F3n = {j: g["F3n"][str(j)] * L23 ** q * (1 + 1e-14) * INF for j in range(1, K + 1)}    # factor and 1/1998 inside
W125 = 21 ** q / (4.0087 * 21 ** 2 + 2 * E2(21))
assert all(p ** q / (4.0087 * p * p + 2 * E2(p)) <= W125 for p in range(21, 5000))
RF = {m: g["RF"][str(m)] for m in range(1, K + 1)}      # RB head, RB tail, F^left, F^sl, RA (c-scaled, outward)
rbfar = {m: LAMF * W125 * (1 + 1e-14) * (RF[m][0] + 2.2 * RF[m][1]) * INF for m in range(1, K + 1)}
lfar = {m: LAMF * (RF[m][2] / 2 + RF[m][3] / 2 + 2 * RF[m][4]) / cmin * INF for m in range(1, K + 1)}
SIG0 = 0.22790 + DIAG + 0.0228
LJ = list(range(5, K + 1)); RM = list(range(1, K + 1))
def P_up(x): return x ** q * (1 + 1e-14)
def P_lo(x): return x ** q * (1 - 1e-14)
def step(s, X, t, T=float):
    w = [sum(T(Ninv[kp][k2]) * (sum(T(UL[(k2 + 1, col)]) * s[col] for col in LJ) + T(LAMF * F12[k2 + 1] + F3n[k2 + 1]) * X) for k2 in range(4)) for kp in range(4)]
    Xs = max(s[j] / T(P_lo(j)) for j in LJ)
    Xt = max(t[m] / T(P_lo(m)) for m in RM)
    s2 = {j: T(CEN[j]) / 2 + sum(T(UL[(j, k)]) * s[k] for k in LJ) + T(LAMF * F12[j] + F3n[j]) * X + sum(T(UL[(j, kp + 1)]) * w[kp] for kp in range(4)) for j in LJ}
    colscale = X * T(P_up(Lcap))
    X2 = T(QMID) + T(SIG0) * max(X, Xs, Xt) + T(0.33) * max(w) / T(P_lo(21))
    t2 = {m: T(qt_r[m]) + sum(T(UR[(m, p)]) * t[p] for p in RM) + T(rbfar[m]) * X + T(lfar[m]) * colscale + T(0.002) * T(P_up(m)) * X for m in RM}
    return s2, w, X2, t2
s = {j: 0.0 for j in LJ}; X = 0.0; t = {m: 0.0 for m in RM}
for it in range(100000):
    s2, w, X2, t2 = step(s, X, t)
    dlt = max(abs(s2[j] - s[j]) for j in LJ) + abs(X2 - X) + max(abs(t2[m] - t[m]) for m in RM)
    s, X, t = s2, X2, t2
    if dlt < 1e-12: break
infl = 1 + 1e-9
sb = {j: Fr(s[j] * infl) for j in LJ}; Xb = Fr(X * infl); tb = {m: Fr(t[m] * infl) for m in RM}
s3, wb, X3, t3 = step(sb, Xb, tb, T=Fr)
ok = all(s3[j] <= sb[j] for j in LJ) and X3 <= Xb and all(t3[m] <= tb[m] for m in RM)
slack = min([1 - float(s3[j] / sb[j]) for j in LJ] + [1 - float(X3 / Xb)] + [1 - float(t3[m] / tb[m]) for m in RM])
f = float
print("%s %s" % (DIR, os.path.relpath(RENVL, HERE)))
print("LFP: Lambda_f = %.4f*1.3 = %.5f  q_mid = %.6f  sigma0 = 0.2279 + %.4f + 0.0228 = %.4f ; right centring %.3f ; iterations %d" % (LAM01, LAMF, QMID, DIAG, SIG0, g["CENR"], it))
print("EXACT post-fixed-point check F(xbar) <= xbar: %s  (smallest relative slack over the 37 coordinates %.2e)" % (ok, slack))
print("X_far <= %.5f ; wall c b_k <= %s vs rooms %s ; margin row 1 = %.4f" % (f(Xb), [round(f(x), 4) for x in wb], [round(x, 4) for x in rooms], 1 - f(wb[0]) / rooms[0]))
print("wall check c b_k < room_k (k=1..4): %s" % all(f(wb[k]) < rooms[k] for k in range(4)))
print("s_j (j=5..20) <= %s" % [round(f(sb[j]) * (1 + 1e-12) + 0.005, 2) for j in LJ])
ms = max(f(sb[j]) / j ** q for j in LJ); mt = max(f(tb[m]) / m ** q for m in RM)
jm = max(LJ, key=lambda j: f(sb[j]) / j ** q); mm = max(RM, key=lambda m: f(tb[m]) / m ** q)
print("max s_j/j^{5/4} = %.4f (j=%d) ; max t_m/m^{5/4} = %.4f (m=%d) ; X_far = %.5f" % (ms, jm, mt, mm, f(Xb)))
# lumping inequalities, exact
L1l = max(max(sb.values()), max(wb)); L1r = Xb * Fr(P_lo(23))
L2ok = all(tb[m] <= Xb * Fr(P_lo(m)) for m in RM)
print("LUMP L1 (exact): max(max s, max w) = %.3f <= X_far 23^{5/4} = %.3f : %s, margin %.2f %%" % (f(L1l), f(L1r), L1l <= L1r, 100 * (1 - f(L1l) / f(L1r))))
print("LUMP L2 (exact): max t_m/m^{5/4} = %.4f <= X_far = %.4f : %s, margin %.2f %%" % (mt, f(Xb), L2ok, 100 * (1 - mt / f(Xb))))
room = {int(k): v for k, v in g["room_right"].items()}
print("t_m (m=1..20) <= %s" % [round(f(tb[m]) * (1 + 1e-12) + 0.0005, 3) for m in RM])
rat = {m: f(tb[m]) / room[m] for m in range(3, 21)}
print("right no-crossing t_m/room_m (m=3..10) = %s ; margin m=3 = %.2f %%" % ([round(rat[m] + 5e-5, 4) for m in range(3, 11)], 100 * (1 - rat[3])))
print("max over m>=3 of t_m/room_m = %.4f (m=%d)" % (max(rat.values()), max(rat, key=rat.get)))
print("b_max at c=1998: X_far 23^{5/4}/1998 = %.4f ; for every c: X_far * 0.025690 = %.4f ; s_max/1998 = %.4f ; t_max/1998 = %.4f" % (f(Xb) * 23 ** q / 1998, f(Xb) * 0.025690, max(f(x) for x in sb.values()) / 1998, f(Xb) * 20 ** q / 1998 if False else max(f(x) for x in tb.values()) / 1998))
sh = max(lfar[m] * f(Xb) * Lcap ** q / f(tb[m]) for m in RM)
print("share of the P1+P2+RA term in t_m: max_m %.5f ; share of F3' in left rows' far term: max_j %.5f" % (sh, max(F3n[j] / (LAMF * F12[j] + F3n[j]) for j in range(1, 21))))
print("inputs: C'_m = c r'_m + %.3f (m=1,3,20): %s ; C_j (j=5,20): %.3f %.3f" % (g["CENR"], [round(2 * qt_r[m], 4) for m in (1, 3, 20)], CEN[5], CEN[20]))
print("full digits: X_far %.9f ; w %s ; Xs %.9f ; Xt %.9f ; L1 %.6f / %.6f ; t_3 %.6f room_3 %.6f ; t_1 %.6f t_2 %.6f t_20 %.6f ; s_20 %.6f s_5 %.6f" % (
    f(Xb), ["%.7f" % f(x) for x in wb], ms, mt, f(L1l), f(L1r), f(tb[3]), room[3], f(tb[1]), f(tb[2]), f(tb[20]), f(sb[20]), f(sb[5])))
