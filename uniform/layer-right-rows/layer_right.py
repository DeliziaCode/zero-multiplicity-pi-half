#!/usr/bin/env python3
"""Right-layer rows: bounds of c * r_m for the right rows m = 1..20 (row j = c+1-m) (Computations 'prefactors and second-order
suprema' and 'node offsets', Appendix A; input of the right residual table of Appendix C).

Python-flint ball arithmetic; every c >= den - 2, u = 1/(c+2) <= u0 = 1/den, tau in [0,1]. Bound of c * r_m, with
r_m >= |rhat_j(y)| = |sum_k D_jk|, at the member's nodes y = x. Mirror form of Lemma 'cell identity' (Lemma 'cell identity,
mirror form'): right-layer column with mirror index p (cell [n - p^2 - 1, n - p^2], node y = n - v_p, 1 - theta_p = v_p - p^2):
  D_jk = sigma_k [ -2 (1 - theta_k) Rbar_j(a_k) + 2 int_{y_k}^{a_k + 1} R_j ]    (exact)
  => |D_jk| <= 2 (1-theta) Ub'_mp + (1-theta)^2 s2'_mp, with
     Ub'_mp = |Iinf'_mp - delta_mp| + u E'_mp (E' table data/mirror-K20-u1000-NS64.txt, the mirror convergence table produced
        by mirror_model.py; limit entries as acb.integral balls of the right-layer limit density),
     s2'_mp = sup G'_m * sup |psi'_v| on v in [p^2, p^2 + Th'_p/cmin] (p != m; closed form |R_m| = G'_m |sin psi'|, psi'(v_p) = 0),
     s2'_mm = sup |R_m'| by the product form (the value used is computed in floating point with relative margins 1e-9 and
       1e-6 and asserted to be at least the upper end of a ball-arithmetic enclosure of the same bound: DIAG lines);
  c (1 - theta_p) <= Th'_p = min(2.0043 p^2 + 0.0052, box enclosure of (v_p - p^2)/u) (Lemmas 'node shift' and 'dipole weight').
Far columns (Theorem 'far columns, right rows', with the dipole weight):
  P1 (left columns 2..20) and P2 (sliver cell [3,4]): |D| <= 2 int|R_j|; c * (u0-box bound) <= bound / u0;
  RA (x_k + 1 <= 0.3 n): |D| <= (1/2) G*Phi*; c * count * HA <= RA / u0;
  RB (x_k + 1 > 0.3 n, mirror index p >= 21): |D| <= w_p G*Phi*, c w_p <= min(c/2, 4.0087 p^2 + 2E(p)); the cell bound of the
     right far-column theorem; head p <= P0 cell by cell; p > P0 by a u-free per-p bound (max over u of weight x (1 - s)^-3).
Usage: python3 layer_right.py den P0 P1 NS [dump.json]    (the note's run: 2000 200 5000 16)
Prints: the limit-entry check, per row m a DIAG line (diagonal second-order bound) and the parts of c r_m, the RA column sum, the 'CRR' lines (c r_m and the lower end of c(v_m - m^2)).
"""
import sys, os, time, re, math, json
DUMP = {'K': {}, 'S2R': {}, 'Thp': {}, 'Thp_lo': {}, 'xpm_hi': {}, 'rows': {}, 'diag': {}}
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
import mirror_model as MR
from mirror_model import *
from hyperdual import DT
from flint import arb, acb, ctx
import numpy as np

den = int(sys.argv[1]); P0 = int(sys.argv[2]); P1 = int(sys.argv[3]); NS = int(sys.argv[4])
KM = 20
u0f = 1.0 / den
u0 = arb(1) / den
pi = arb.pi()
cmin = den - 2
Nmin = den - 1
t0 = time.time()
up = lambda x: float(x.upper()) if isinstance(x, arb) else float(x)

# ---------------- right model box at u0 ----------------
M = ModelR(KM); m_ = M.m
ok, vb, info = tail(M, u0f, verbose=False)
assert ok, "right tail failed"
V0, uint, tau = info["V0"], info["uint"], info["tau"]
Qt = tail_quantities(M, vb, info)
Vb = [M.var(i, V0[i] + uint * vb[i]) for i in range(m_)]
uu = M.var(m_, uint)
CR = ConvR(M, Vb, uu, tau)
Xhi = float(CR.X.v.upper()); r_hi = 1 + arb(Xhi) * u0 * u0
nu_lo = 4 / (pi * pi)
delta = arb("1.01e-5")          # constant delta of the dipole lemma (1e-6 would fail at s = sigma_eta/2)
n_lo = nu_lo / (u0 * u0)

# c (1 - theta_p) = c (v_p - p^2): two-sided
Thp = {}; Thp_lo = {}; vlo = {}; vhi = {}
for p in range(1, KM + 1):
    q0, Rr, qv = Qt["x%d" % p]
    assert abs(float(q0.mid()) - p * p) < 1e-9
    ru = float(Rr.upper()); rl = float(Rr.lower())
    # Only the mirror convergence tail enclosure (v_p - p^2)/u in Rr is used (rigorous for every u <= u0); c(v_p - p^2) = (c/(c+2)) u^{-1}(v_p - p^2)
    assert ru > 0
    Thp[p] = ru * (1 + 1e-12)
    lo_box = rl * cmin / (cmin + 2) if rl > 0 else 0.0
    Thp_lo[p] = max(lo_box, 0.0) * (1 - 1e-9)
    DUMP['Thp'][p] = Thp[p]; DUMP['Thp_lo'][p] = Thp_lo[p]
    vlo[p] = float(p * p); vhi[p] = p * p + Thp[p] / cmin
print("right box u0=1/%d ok; X<=%.5f; c(1-theta_p) in: %s" % (den, Xhi, " ".join("%d:[%.3f,%.3f]" % (p, Thp_lo[p], Thp[p]) for p in (1, 2, 3, 4, 5, 10, 20))), flush=True)

# ---------------- section entries ----------------
def I_ball_R(j, k):
    """right-layer limit entry Iinf'_jk = int over the cell (signed for k = j: int R_k), as acb.integral ball (w = sqrt(v))"""
    lo, hi = acb(k), acb(k * k + 1).sqrt()
    if j == k:
        f = lambda w, a: 4 * k * k * (acb.pi() * (w - k)).sinc() / (w + k)
    else:
        sg = 1 if j > k else -1
        f = lambda w, a: 4 / acb.pi() * (acb.pi() * (w - k)).sin() * j * j / (sg * (j * j - w * w))
    return acb.integral(f, lo, hi).real
IB = [[I_ball_R(j, k) for k in range(1, KM + 1)] for j in range(1, KM + 1)]
Iabs = np.zeros((KM, KM))
for j in range(KM):
    for k in range(KM):
        b = IB[j][k] - (1 if j == k else 0)
        Iabs[j, k] = float(abs(b).upper()) * (1 + 1e-12)
Etab = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mirror-K20-u%d-NS64.txt" % (10000 if den >= 10000 else 1000))
Ep = np.zeros((KM, KM))
for ln in open(Etab):
    mm = re.match(r"j=(\d+) k=(\d+)\s+E=(\S+)", ln)
    if mm:
        Ep[int(mm[1]) - 1, int(mm[2]) - 1] = float(mm[3])
assert (Ep > 0).sum() == KM * KM
Ub = Iabs + u0f * Ep * (1 + 1e-12) + 1e-15
print("limit entries: max ball radius %.2e; E' table %s; Ub diag %s" % (max(float(IB[j][k].rad()) for j in range(KM) for k in range(KM)), os.path.basename(Etab),
      " ".join("%.4f" % Ub[i, i] for i in range(5))), flush=True)

# ---------------- second-order inputs ----------------
def Gpsi(mm, p, vv):
    """(|G'_m|, |psi'_v|) on the ball vv of the right cell p (p != mm), over the u-box"""
    nd = CR.node(mm)
    V = AD(vv)
    td = CR.tdata(DT(V, AD(arb(1))), p)
    u, nu = CR.u, CR.nu
    d = nd["vj"] - V
    rho1 = 1 - u * u * d / (nu - u * u * (V + 1))
    rho3 = 1 - u * u * d / (nu - u * u * (V + 3))
    G = nd["Nj"] * rho1 * rho3 * (td["Pm"].a / nd["Pm"]) / (4 * nd["phiR"] * PI * td["th"].a * td["sv"].a * d)
    return float(abs(G.v).upper()), float(abs(td["psi"].b.v).upper())

def s2_off(mm, p):
    w = (vhi[p] - vlo[p]) / NS
    sG = 0.0; sP = 0.0
    for s in range(NS):
        vv = arb(vlo[p] + w * s) + arb("0.5 +/- 0.5") * arb(w) * (1 + 1e-12)
        g, ps = Gpsi(mm, p, arb(vlo[p]) + arb(w) * s + arb("0.5 +/- 0.5") * arb(w))
        sG = max(sG, g); sP = max(sP, ps)
    return sG * sP

def xp_lo_mirror(p):
    """lower bound of the mirror position v_p for 21 <= p <= 1000 (theta'_p >= theta'_20 - ... >= 19.99 + (p - 20), right far-column theorem) """
    v = arb("19.99") + (p - 20)
    q = pi * u0 * v / 2
    return float((v * v * (q.sin() / q) ** 2).lower()) * (1 - 1e-12)

def diag_S(mm):
    """sup over v in [m^2, v_m^hi] of |sum_{i != m} 1/(v - v_i)| = |P - Q|, P = sum_{p<m} 1/(v - v_p), Q = sum over nodes with v_i > v"""
    lo, hi = vlo[mm], vhi[mm]
    Plo = Phi_ = 0.0
    for p in range(1, mm):
        assert lo - vhi[p] > 0
        Plo += 1.0 / (hi - vlo[p]); Phi_ += 1.0 / (lo - vhi[p])
    Qlo = Qhi = 0.0
    for p in range(mm + 1, KM + 1):
        Qlo += 1.0 / (vhi[p] - lo); Qhi += 1.0 / (vlo[p] - hi)
    for p in range(21, 1001):
        Qhi += 1.0 / (xp_lo_mirror(p) - hi)
        if p < 500:
            Qlo += 1.0 / (lam_hi * p * p + 3.2 / Nmin - lo)    # v_p <= t0_p + 3.2/N (node-shift lemma right half), t0_p = n sin^2(p pi/(2N)) <= lam_hi p^2
    # 1000 < p <= N/2: v_p >= 0.8105 p^2 - 0.0033; nodes beyond N/2 (fewer than N/2): v >= 0.8105 (N/2)^2 - 0.0033 >= 0.2 N^2
    Qhi += sum(1.0 / (0.8105 * p * p - 0.0034 - hi) for p in range(1001, 400000)) + 1.0 / (0.8105 * 399999 - hi / 400000.0)
    Qhi += 0.5 / (0.2 * Nmin - 402.0 / Nmin)
    return max(Phi_ - Qlo, Qhi - Plo) * (1 + 1e-9)

def diag_S_ball(mm):
    """Ball-arithmetic version of diag_S (added 2026-12-16): the same node ranges, every bound and sum enclosed in python-flint
    balls (no relative margin). Returns (S_m, theta_hi, s'_mm) as exact upper ends, s'_mm = exp(theta_hi S_m) S_m."""
    vlo_b = {p: arb(p * p) for p in range(1, KM + 1)}
    vhi_b = {p: p * p + arb(Thp[p]) / cmin for p in range(1, KM + 1)}
    lo, hi = vlo_b[mm], vhi_b[mm]
    P_lo = arb(0); P_hi = arb(0)
    for p in range(1, mm):
        assert (lo - vhi_b[p]) > 0
        P_lo += 1 / (hi - vlo_b[p]); P_hi += 1 / (lo - vhi_b[p])
    Q_lo = arb(0); Q_hi = arb(0)
    for p in range(mm + 1, KM + 1):
        assert (vlo_b[p] - hi) > 0
        Q_lo += 1 / (vhi_b[p] - lo); Q_hi += 1 / (vlo_b[p] - hi)
    lam_b = CR.nu.v.upper() * pi * pi / 4 * (arb(Nmin + 1) / Nmin) ** 2
    for p in range(21, 1001):
        v = arb("19.99") + (p - 20); q = pi * u0 * v / 2
        xl = v * v * (q.sin() / q) ** 2
        assert (xl - hi) > 0
        Q_hi += 1 / (xl - hi)
        if p < 500:
            Q_lo += 1 / (lam_b * p * p + arb("3.2") / Nmin - lo)
    c8 = arb("0.8105"); hh = hi + arb("0.0034")
    for p in range(1001, 400000):
        Q_hi += 1 / (c8 * p * p - hh)
    Mt = 400000      # sum_{p >= Mt} 1/(c8 p^2 - hh) <= (1/(c8 (Mt - 1))) / (1 - hh/(c8 Mt^2))
    Q_hi += 1 / (c8 * (Mt - 1)) / (1 - hh / (c8 * Mt * Mt))
    Q_hi += arb("0.5") / (arb("0.2") * Nmin - arb(402) / Nmin)
    x = (P_hi - Q_lo).upper(); y = (Q_hi - P_lo).upper()
    D = x if x > y else y
    th = (hi - lo).upper()
    s2 = ((th * D).exp() * D).upper()
    return D, th, s2

# ---------------- far parts, computed later with the left box for P2 ----------------
def E_(p):
    return 4.0386 / (1 - 3.01232 / (p * p))

def sp_hi(p):   # upper bound of s' = x'_p / n for the mirror node p >= 21 (theta' <= theta'_20^hi + (p - 20)(1 + 1.002 u0)), at u0
    v = th20hi + (p - 20) * (1 + 1.002 * u0f)
    a = math.pi * u0f * v / 2
    return math.sin(min(a, math.pi / 2)) ** 2 * (1 + 1e-12)

nu_hi_f = float(CR.nu.v.upper())
lam_hi = nu_hi_f * math.pi ** 2 / 4 * ((Nmin + 1.0) / Nmin) ** 2 * (1 + 1e-12)   # n (pi/(2N))^2 = nu (N+1)^2 pi^2/(4 N^2), sin x <= x; decreasing in N
print("lam_hi = %.7f (t0_p <= lam_hi p^2 for every c >= %d)" % (lam_hi, cmin), flush=True)
nd20 = CR.node(KM)
th20hi = float(nd20["th"].v.upper()); th20lo = float(nd20["th"].v.lower())
assert th20lo >= 19.99

res = {}; parts = {}
for mm in range(1, KM + 1):
    nd = CR.node(mm)
    xpm_hi = float(nd["vj"].v.upper())
    DUMP['xpm_hi'][mm] = xpm_hi
    Kexpr = nd["Nj"] * (CR.nu - CR.u * CR.u * (nd["vj"] + 1)) * (CR.nu - CR.u * CR.u * (nd["vj"] + 3)) / (4 * nd["phiR"] * CR.r * CR.r * CR.r * CR.r * nd["Pm"])
    Khi = float(Kexpr.v.upper())
    DUMP['K'][mm] = [float(Kexpr.v.lower()), Khi]
    # section
    first = 0.0; second = 0.0; terms = []
    for p in range(1, KM + 1):
        f1_ = 2 * Thp[p] * Ub[mm - 1, p - 1]
        if p == mm:
            S = diag_S(mm)
            th_hi = vhi[mm] - vlo[mm]
            s2 = math.exp(th_hi * S) * S * 1.000001
            Db, thb, s2b = diag_S_ball(mm)
            assert arb(s2) >= s2b, ("diagonal: float value below the ball bound", mm)
            DUMP['diag'][mm] = dict(S_ball=float(Db.upper()), theta_ball=float(thb.upper()), s_mm_ball=float(s2b.upper()), s_mm_used=s2)
            print("DIAG m=%2d  S_m <= %.9f  theta_hi = %.9f  s'_mm <= %.9f (ball)  value used %.9f" % (
                mm, float(Db.upper()), float(thb.upper()), float(s2b.upper()), s2), flush=True)
        else:
            s2 = s2_off(mm, p)
            DUMP['S2R']['%d,%d' % (mm, p)] = s2
        s_ = Thp[p] ** 2 / cmin * s2
        first += f1_; second += s_
        terms.append((p, f1_, s_))
    first *= 1 + 1e-12; second *= 1 + 1e-12
    # RB head p = 21..P0 with weight 4.0087 p^2 + 2E(p): cell <= 4 K r^2 (1+d) f1/(tau (tau - x'_m)), tau = v_p^lo - 1
    A0 = 4 * Khi * float(r_hi.upper()) ** 2 * (1 + 1.01e-5) * (1 + 1e-9)
    head = 0.0
    for p in range(21, P0 + 1):
        sh = sp_hi(p)
        assert sh < 0.7
        nl = float(n_lo.lower())
        f1 = (math.pi ** 4 / 16) / ((1 - sh) ** 3 * (1 - 4 / (nl * (1 - sh))) ** 3) * (1 + 1e-12)
        tau_ = xp_lo_mirror(p) - 1
        head += (4.0087 * p * p + 2 * E_(p)) * A0 * f1 / (tau_ * (tau_ - xpm_hi))
    head *= 1 + 1e-9
    # RB tail p > P0: u-free per-p bound T(p) = A0 (pi^4/16) Fn * max(Ta, Tb)
    # RB columns have y_k + 1 > 0.3 n, so s = x'_p / n < 0.7 + 1/n and n (1 - s) > 0.3 n - 1: cap s <= 0.7 + 1/n_lo
    nl_ = float(n_lo.lower()); scap = 0.7 + 1.0 / nl_; c3 = (0.3 - 1.0 / nl_) ** 3 * (1 - 1e-12)
    Fn = 1.0 / (1 - 4 / (0.3 * nl_ - 1)) ** 3 * (1 + 1e-12)
    tail_ = 0.0
    for p in range(P0 + 1, P1 + 1):
        W = 4.0087 * p * p + 2 * E_(p)
        thh = th20hi + (p - 20) * (1 + 1.002 * u0f)
        B = math.pi * thh / 4                                   # c/2 <= 1/(2u) <= B / asin(sqrt(s))
        smax = min(scap, sp_hi(p))
        sc = math.sin(B / W) ** 2 if B / W < math.pi / 2 else 1.0
        # max over u in (0, u0] of min(c/2, W)(1 - s)^-3, with a = asin(sqrt(s)) and c/2 <= B/a: the branch a <= B/W (weight W)
        # increases in a; on the capped branch B/(a cos^6 a) has one interior minimum, so the maximum is the larger of the values
        # at the cap switch a = B/W (s = sc) and at the end s = smax (or the value at smax if the switch lies beyond it)
        if sc >= smax:
            Wm = W / (1 - smax) ** 3
        else:
            Wm = max(W / (1 - sc) ** 3, B / (math.asin(math.sqrt(smax)) * (1 - smax) ** 3))
        if mm == 1 and p in (201, 1000, 5000):
            print("   RB tail weight p=%d: W_p=%.7f (limit u->0), at the cap switch %.7f, at s_max %.7f -> max %.7f"
                  % (p, W, W / (1 - min(sc, smax)) ** 3, (B / (math.asin(math.sqrt(smax)) * (1 - smax) ** 3)) if sc < smax else W / (1 - smax) ** 3, Wm), flush=True)
        if p <= 1000:
            tau_ = xp_lo_mirror(p) - 1
        else:
            tau_ = 0.8105 * p * p - 1.0034
        Ta = Wm / (tau_ * (tau_ - xpm_hi))
        Tb = 0.0
        if p >= Nmin / 2:                                         # mirror index beyond N/2 (only when N < 2p): weight <= c/2 < p, (1-s)^-3 <= (0.3 - 1/n)^-3
            tb = 0.8105 * (p / 2.0 - 1) ** 2 - 1.0034
            Tb = p / c3 / (tb * (tb - xpm_hi))
        tail_ += max(Ta, Tb)
    # p > P1: Wm <= (4.0087 p^2 + 8.2)(1 + 0.2/p^2) (s_c <= (pi/(16 p))^2 1.01), tau >= 0.8105 p^2 - 1.0034 - 401: sum <= 4.0088*1.0001/0.8105^2 / (P1 - 1) * (1 + 1e-3)
    tail_ += 4.0088 * 1.0001 / 0.8105 ** 2 / (P1 - 1) * 1.001 * 1.01
    # Mirror indices p > N/2 (when N/2 > P1 they are not in the loop, and 0.8105 p^2 is no lower bound there): weight c w <= c/2 < N/2,
    # (1-s)^-3 <= (0.3 - 1/n)^-3 (cell in RB: x_k + 1 > 0.3 n), v_p >= v_{ceil(N/2)} >= 0.8105 (N/2)^2 - 0.0034, fewer than N/2 such columns:
    # sum <= (N/2)(N/2)/(0.3 - 1/n)^3 / ((0.2025 N^2 - 1.0034)(0.2025 N^2 - 1.0034 - 402)), decreasing in N -> value at Nmin
    tbN = 0.8105 * (Nmin / 2.0) ** 2 - 1.0034
    tail_ += (Nmin / 2.0) ** 2 / c3 / (tbN * (tbN - 402.0))
    tail_ *= A0 * (math.pi ** 4 / 16) * Fn * (1 + 1e-9)
    parts[mm] = dict(first=first, second=second, head=head, tail=tail_, K=Khi, xpm=xpm_hi, terms=terms)
    print("m=%2d K_R<=%.5f  section first %.4f second %.4f | RB head(21..%d) %.4f tail %.4f (%.0fs)" % (mm, Khi, first, second, P0, head, tail_, time.time() - t0), flush=True)

# ---------------- P1, P2, RA (scaled by 1/u0) ----------------
import sliver_cell as SL
from left_setup import setup as setupL
ML, mL, vbL, CB, CZ = setupL(20, u0f)
SA = 1 / (arb(20) - CB.V[1].v.upper() / pi - arb("0.5"))
td = AD(arb(3) + arb("0.05")); tdd = CB.tdata(td, 0)
PB = arb(float((tdd["v"].v - CB.b.v).abs_upper()))
NSo = 256
def _gt(t):
    return t / ((t - 1) * (t - 3))
G21 = 0.0
for k in range(21, 1001):
    v = k - 0.01; q = math.pi * u0f * v / 2
    xl = v * v * (math.sin(q) / q) ** 2 * (1 - 1e-12)
    G21 += _gt(xl - 1)
G21 += sum(1.0 / (0.8105 * k * k - 5.0) for k in range(1001, 400000)) + 1.0 / (0.8105 * 399999)
G21 *= 1 + 1e-9
print("RA column sum G21 = %.6f" % G21, flush=True)
h_outer = (arb(1) - arb("0.05")) / NSo
deltaA = arb("1.01e-5")
for mm in range(1, KM + 1):
    Khi = arb(parts[mm]["K"])
    xdist = n_lo - 2 * 402
    P1s = arb(0)
    for k in range(2, 21):
        tk = arb(k * k)
        P1s = P1s + pi ** 3 * Khi * r_hi * r_hi * (1 + deltaA) * arb("1.001") * tk ** (arb(3) / 2) / ((tk - 1) * (tk - 3)) / xdist
    xd_s = n_lo - 4 - 402
    fake = dict(Nj=AD(arb(1)), xj=AD(arb(0) - xd_s), phi=AD(arb(1) / 4), Bmp=AD((xd_s + 1) * (xd_s + 3) / Khi))
    CB.cache[99] = fake
    Aa = SL.zone_A(CB, 99, 20, 20)
    Bb, _ = SL.zone_B(CB, 99, PB, SA)
    accC = arb(0)
    for s in range(NSo):
        t = arb("3.05") + h_outer * s + arb("0.5 +/- 0.5") * h_outer
        tdB = CB.tdata(AD(t), 0)
        accC = accC + h_outer * arb(float((abs(tdB["Bmp"].v) / abs(tdB["den"].v)).abs_upper()))
    del CB.cache[99]
    P2s = arb(float(Aa.abs_upper())) + arb(float(Bb.abs_upper())) + Khi * accC / xd_s
    # RA (column by column instead of count x sup): cell k >= 21 with x_k + 1 <= 0.3 n, A_k <= G*Phi* <= C_A g(x_k - 1),
    # g(t) = t/((t-1)(t-3)) decreasing, C_A = (pi^4/4) K r^2 (1+d) / (0.7 (0.7 n - 402)) (right far-column theorem RA cell bound at the cell's lower end);
    # |D| <= w A <= A/2;  c sum_k A_k/2 <= (1/2) C_A' G21 c/(0.7 n - 402) <= (1/2) C_A' G21 / (0.7 nu_lo cmin - 402/cmin)
    # (C_A = C_A'/(0.7 n - 402); n >= nu_lo (c+2)^2 >= nu_lo c^2; c/(a c^2 - b) decreasing in c),
    # G21 = sum_{k >= 21} g(x_k^lo - 1): x_k^lo of Lemma 'far window factor' for k <= 1000, 0.8105 k^2 for k > 1000 (RA columns have k <= 0.37 N < N/2).
    cRA = up(arb("0.5") * pi ** 4 / 4 * Khi * r_hi * r_hi * (1 + deltaA) / arb("0.7") * arb(G21) / (arb("0.7") * nu_lo * cmin - arb(402) / cmin))
    # c-scaled: c * 2 * P1 <= 2 P1 / u0 ; c * 2 * P2 <= 2 P2 / u0
    cP1 = up(2 * P1s / u0); cP2 = up(2 * P2s / u0)
    pr = parts[mm]
    tot = (pr["first"] + pr["second"] + pr["head"] + pr["tail"] + cP1 + cP2 + cRA) * (1 + 1e-9)
    res[mm] = tot
    pr.update(cP1=cP1, cP2=cP2, cRA=cRA, tot=tot)
    DUMP['rows'][mm] = {k_: v_ for k_, v_ in pr.items() if k_ != 'terms'}
    big = sorted(pr["terms"], key=lambda z: -(z[1] + z[2]))[:4]
    print("m=%2d  c r_m <= %.4f  [section first-order %.4f, second-order %.4f; RB head %.4f, RB tail %.4f; left cols 2..20 %.4f, sliver %.2e, RA %.4f]  c r_m / m = %.3f"
          % (mm, tot, pr["first"], pr["second"], pr["head"], pr["tail"], cP1, cP2, cRA, tot / mm), flush=True)
    print("      largest section terms (p, 2 Th'_p Ub'_mp, Th'_p^2 s2'/cmin): " + "; ".join("(%d, %.3f, %.3f)" % z for z in big), flush=True)
print("max_m c r_m = %.4f ; max_m c r_m / m = %.4f ; max_m c r_m / m^1.5 = %.4f (%.0fs)" % (max(res.values()), max(res[m] / m for m in res), max(res[m] / m ** 1.5 for m in res), time.time() - t0))
for mm in range(1, KM + 1):
    print("CRR %d %.6f %.6f" % (mm, res[mm], Thp_lo[mm]))

if len(sys.argv) > 5: json.dump(DUMP, open(sys.argv[5], 'w'), indent=0)
