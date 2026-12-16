#!/usr/bin/env python3
"""Left-layer rows: bounds of c * r_j for the rows j = 1..20 (Computations 'prefactors and second-order suprema' and 'node
offsets', Appendix A; input of the left residual table of Appendix C).

Python-flint ball arithmetic; every c >= den - 2, u = 1/(c+2) <= u0 = 1/den, tau in [0,1]. Bound of c * r_j, with
r_j >= |rhat_j(y)| = |sum_k D_jk|, for the rows j = 1..20 of the residual at the member's nodes y = x.
Section columns k <= 20 (cells I_1 = [3,4], I_k = [k^2, k^2+1]; a = left end, theta_k = y_k - a):
  exact identity D_jk = sigma_k [ 2 theta_k Rbar_j(a_k) - 2 int_a^y R_j ]  (Lemma 'cell identity')
  => |D_jk| <= 2 theta_k Ub_jk + theta_k^2 s2_jk, with Ub_jk >= |Rbar_j(a_k) - delta_jk| (section entries from the tables in
     data/, every c >= 998), s2_jk = 2 sup_{I_k} G_j sup_{I_k} Phi_t (k != j, k >= 2; |R_j| = G_j |sin 2Phi|),
     s2_j1 = C_Q |R_j(3.5)|/(3.5 - y_1) (j >= 2), s2_jj = sup_{[a_j,y_j]} |R_j'| by the product form (diagonal; the
     value used is computed in floating point with relative margins 1e-9 and 1e-6 and asserted to be at least the upper end of a
     ball-arithmetic enclosure of the same bound, printed in the DIAG lines);
  c theta_1 <= 14.6553 (Lemma 'the sliver width'), c theta_k <= Th_k = 2.0043 k^2 + E(k) (Lemma 'node shift', k >= 2).
Far columns k >= 21: |D_jk| <= w_k Hhat(x_k - 1) (Lemmas 'dipole envelope' and 'far window factor'), w_k = 2 th(1-th) <=
  (4.0087 k^2 + 2E(k))/N (Lemma 'dipole weight', unclamped); cells 21..K1 individually (x_k >= x_k^lo), the tail by the variable
  gap sqrt(2 x), the end region (x_k + 1 > n/2) by w <= 1/2 and the (n-t)^-1 envelope.
Inputs: data/conv-K20-u2000-NS64.txt, diagrow1-K20-u2000-NS64.txt, sliver-col-u2000-d05.txt, sliver-node1-u2000-d05.txt
  (section-entry error tables E_jk, produced by left_cells.py, left_setup.py and sliver_cell.py of ../shared/lib with
  K0 = 20, den = 2000, NS = 64; the sliver tables with delta = 0.05).
Usage: python3 layer_left.py den K1 NS [dump.json]    (the note's run: 2000 450 16; the optional json receives the per-entry
  inputs K, s2, c theta used for the tables of Appendix A)
Prints: the limit cell integral check, one DIAG line per row j (diagonal second-order bound), one line per row j with the five parts of c r_j, the centring lines CEN/CENMID, |N^-1|, rooms.
"""
import sys, os, time, re, math, json
DUMP = {'K': {}, 'S2L': {}, 'R35': {}, 's2_1': {}, 'xjhi': {}, 'rows': {}, 'diag': {}}
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
from left_setup import setup
from pin_model import *
import pin_model as R
from hyperdual import DT
from flint import arb, ctx
import numpy as np
from mpmath import mp, mpf, quad, sin as msin, pi as mpi, sqrt as msqrt

den = int(sys.argv[1]); K1 = int(sys.argv[2]); NS = int(sys.argv[3])
KM = 20
u0 = arb(1) / den; u0f = 1.0 / den
pi = arb.pi()
t0 = time.time()
M, m, vb, CB, CZ = setup(KM, u0f)
Xhi = arb(float(CB.X.v.upper())); r_hi = 1 + Xhi * u0 * u0
nu_lo = 4 / (pi * pi)
delta = arb("1.1e-5")
up = lambda x: float(x.upper()) if isinstance(x, arb) else float(x)

# ---------- section entries Ub ----------
mp.dps = 25
def S_(t):
    return msin(mpi * t) / (mpi * t) if t != 0 else mpf(1)
def dens(j, w):
    if j == 1:
        return 4 * msqrt(3) * msin(mpi * w) / ((w * w - 1) * msin(mpi * msqrt(3)))
    return 4 * j * j * (j * j - 1) * (w * w - 3) * S_(w - j) / ((j * j - 3) * (w * w - 1) * (w + j))
def I_inf(j, k):
    lo, hi = (msqrt(3), mpf(2)) if k == 1 else (mpf(k), msqrt(k * k + 1))
    return quad(lambda w: dens(j, w), [lo, hi])
from flint import acb
def I_ball(j, k):
    """rigorous ball of the limit cell integral (python-flint acb.integral)"""
    s3 = acb(3).sqrt()
    if j == 1:
        f = lambda w, a: 4 * s3 * (acb.pi() * w).sin() / ((w * w - 1) * (acb.pi() * s3).sin())
    else:
        f = lambda w, a: 4 * j * j * (j * j - 1) * (w * w - 3) * (acb.pi() * (w - j)).sinc() / ((j * j - 3) * (w * w - 1) * (w + j))
    lo, hi = (s3, acb(2)) if k == 1 else (acb(k), acb(k * k + 1).sqrt())
    return acb.integral(f, lo, hi).real
IB = [[I_ball(j, k) for k in range(1, KM + 1)] for j in range(1, KM + 1)]
I = np.array([[float(IB[j][k].mid()) for k in range(KM)] for j in range(KM)])
Irad = np.array([[float(IB[j][k].rad()) * 2 + 1e-300 for k in range(KM)] for j in range(KM)])
Imp = np.array([[float(I_inf(j, k)) for k in range(1, KM + 1)] for j in range(1, KM + 1)])
print("limit cell integrals: max |acb - mpmath| = %.2e, max ball radius %.2e" % (np.abs(I - Imp).max(), Irad.max()))
Eps = np.zeros((KM, KM))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
def reade(f, filt):
    for ln in open(f):
        mm = re.match(r"j=(\d+) k=(\d+)\s+E=(\S+)", ln)
        if mm and filt(int(mm[1]), int(mm[2])):
            Eps[int(mm[1]) - 1, int(mm[2]) - 1] = u0f * float(mm[3])
reade(DATA + "/conv-K20-u%d-NS64.txt" % den, lambda j, k: j >= 2 and k >= 2 and j != k)
reade(DATA + "/diagrow1-K20-u%d-NS64.txt" % den, lambda j, k: (j == k and k >= 2) or (j == 1 and k >= 2))
for ln in open(DATA + "/sliver-col-u%d-d05.txt" % den):
    mm = re.match(r"j=(\d+)\s.*EPS_j=(\S+)", ln)
    if mm: Eps[int(mm[1]) - 1, 0] = float(mm[2])
for ln in open(DATA + "/sliver-node1-u%d-d05.txt" % den):
    mm = re.search(r"EPS_11 = .*<= (\S+) for every", ln)
    if mm: Eps[0, 0] = float(mm.group(1))
assert (Eps > 0).sum() == KM * KM
# quad error of mpmath at 25 digits is far below the 1e-12 slack added here
Eps = Eps + Irad + 1e-15          # ball radius of the limit integral (float mid) folded into eps
Ub = np.where(np.eye(KM) > 0, np.abs(I - np.eye(KM)), np.abs(I)) + Eps

# ---------- theta bounds ----------
def E(k):
    return 4.0386 / (1 - 3.01232 / (k * k))
Th = [None, 14.6553] + [2.0043 * k * k + E(k) for k in range(2, KM + 1)]      # c theta_k <= Th[k]
cmin = 998

# ---------- node data ----------
xs_hi = {}; xs_lo = {}
for j in range(1, KM + 1):
    xj = CB.node(j)["xj"].v
    xs_hi[j] = float(xj.upper()); xs_lo[j] = float(xj.lower())
# sharper node positions (every c >= 998): k^2 <= x_k <= k^2 + Th_k/c (k >= 2), 3 <= x_1 <= 3 + 14.6553 u
xr = {1: (3.0, 3.0 + 14.6553 / 1000)}
for k in range(2, KM + 1):
    xr[k] = (float(k * k), k * k + Th[k] / cmin)

def Kpref(j):
    nd = CB.node(j)
    if j == 1:
        return (nd["Nj"] * (nd["xj"] - 1) * nd["wt"] / (4 * nd["phi3"] * nd["A3B3"])).v
    return (nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) / (4 * nd["phi"] * nd["Bmp"])).v

def Gball(j, t):
    """G_j(t) = |R_j(t)| / |sin 2Phi(t)| (closed form, Conv rig) for a ball t (AD constant), value over the u-box"""
    td = CB.tdata(AD(t), 1)
    nd = CB.node(j)
    if j == 1:
        g = nd["Nj"] * (nd["xj"] - 1) * (nd["wt"] / (nd["phi3"] * nd["A3B3"])) * td["Bmp"] / (4 * td["den"] * (AD(t) - nd["xj"]))
    else:
        g = nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) * (td["Bmp"] / nd["Bmp"]) / (4 * nd["phi"] * td["den"] * (AD(t) - nd["xj"]))
    return abs(g.v)

def Phit_ball(t):
    """Phi_t = (1/2) d/dt psi (Conv2.tdata_dt, DT jet), value over the u-box"""
    td = CB.tdata_dt(DT(AD(t), AD(arb(1))), 1)
    return abs(td["psi"].b.v) / 2

def s2_off(j, k):
    sG = arb(0); sP = arb(0)
    h = arb(1) / NS
    for s in range(NS):
        t = arb(k * k) + h * s + arb("0.5 +/- 0.5") * h
        sG = max(sG, arb(float(Gball(j, t).upper())), key=lambda z: float(z.upper()))
        sP = max(sP, arb(float(Phit_ball(t).upper())), key=lambda z: float(z.upper()))
    return 2 * sG * sP

def dist_sum(j, lo, hi):
    """upper bound of sum_{i != j} 1/dist(y_i, [lo, hi]) over all nodes (i <= 20 from xr; i > 20: y_i >= 0.8105 i^2 - and >= x_20 + 1)"""
    s = 0.0
    for i in range(1, KM + 1):
        if i == j:
            continue
        a, b = xr[i]
        d = lo - b if b < lo else a - hi
        assert d > 0
        s += 1.0 / d
    # i > 20: y_i >= x_i^lo = (i-0.01)^2 sinc^2(pi u0 (i-0.01)/2) for 21 <= i <= 1000 (left far-column theorem Lemma 2), y_i >= 0.8105 i^2 for 1000 < i <= N/2
    # (node-shift lemma: y_i >= t0_i = i^2 lambda_i >= 0.8105 i^2), and the < N/2 nodes beyond N/2 lie in [n/2, n]: their sum <= N/(n - 2 hi) <= 0.0025
    tail = 0.0
    for i in range(21, 1001):
        v = i - 0.01; q = math.pi * u0f * v / 2
        yi = v * v * (math.sin(q) / q) ** 2 * (1 - 1e-12)
        assert yi > hi
        tail += 1.0 / (yi - hi)
    tail += sum(1.0 / (0.8105 * i * i - hi) for i in range(1001, 200000)) + 1.0 / (0.8105 * 199999 - hi / 200000.0)
    tail += 0.0025
    return s + tail

def diag_D(j, lo, hi):
    """sup over t in [lo, hi] = [a_j, y_j^hi] of |R_j'/R_j| = |P - Q|, P = sum_{i<j} 1/(t - y_i) > 0, Q = sum_{i>j} 1/(y_i - t) > 0,
    from two-sided node ranges: y_i in xr[i] (i <= 20); 21 <= i <= 499: y_i in [x_i^lo, 1.002005 i^2 + 0.0041] (node-shift lemma, N >= 999),
    i > 499: only lower bounds (Q_hi as in dist_sum; Q_lo uses i <= 499 only, a valid lower bound)."""
    Plo = Phi_ = 0.0
    for i in range(1, j):
        a, b = xr[i]
        assert lo - b > 0
        Plo += 1.0 / (hi - a); Phi_ += 1.0 / (lo - b)
    Qlo = Qhi = 0.0
    for i in range(j + 1, KM + 1):
        a, b = xr[i]
        Qlo += 1.0 / (b - lo); Qhi += 1.0 / (a - hi)
    for i in range(21, 500):
        v = i - 0.01; q = math.pi * u0f * v / 2
        ylo = v * v * (math.sin(q) / q) ** 2 * (1 - 1e-12)
        yhi = 1.002005 * i * i + 0.0041
        Qlo += 1.0 / (yhi - lo); Qhi += 1.0 / (ylo - hi)
    for i in range(500, 1001):
        v = i - 0.01; q = math.pi * u0f * v / 2
        Qhi += 1.0 / (v * v * (math.sin(q) / q) ** 2 * (1 - 1e-12) - hi)
    Qhi += sum(1.0 / (0.8105 * i * i - hi) for i in range(1001, 200000)) + 1.0 / (0.8105 * 199999 - hi / 200000.0) + 0.0025
    return max(Phi_ - Qlo, Qhi - Plo) * (1 + 1e-9)


def diag_D_ball(j):
    """Ball-arithmetic version of the diagonal bound (added 2026-12-16): the same node ranges as diag_D, every node bound and
    sum enclosed in python-flint balls (no relative margin), on [lo, hi] = [a_j, a_j + Th_j/998] (a_1 = 3, hi = 3 + 14.6553/1000).
    Returns (Delta_j, theta_hi, s_jj) as exact upper ends, s_jj = exp(theta_hi Delta_j) Delta_j >= sup_{[a_j,y_j]} |R_j'|."""
    def Thb(k):
        return arb("2.0043") * k * k + arb("4.0386") / (1 - arb("3.01232") / (k * k))
    def xrb(i):
        if i == 1:
            return (arb(3), 3 + arb("14.6553") / 1000)
        return (arb(i * i), i * i + Thb(i) / cmin)
    lo, hi = xrb(j)[0], xrb(j)[1]
    if j == 1:
        lo = arb(3)
    P_lo = arb(0); P_hi = arb(0)
    for i in range(1, j):
        a, b = xrb(i)
        assert (lo - b) > 0
        P_lo += 1 / (hi - a); P_hi += 1 / (lo - b)
    Q_lo = arb(0); Q_hi = arb(0)
    for i in range(j + 1, KM + 1):
        a, b = xrb(i)
        assert (a - hi) > 0
        Q_lo += 1 / (b - lo); Q_hi += 1 / (a - hi)
    for i in range(21, 1001):
        v = arb(i) - arb("0.01"); q = pi * u0 * v / 2
        ylo = v * v * (q.sin() / q) ** 2
        assert (ylo - hi) > 0
        Q_hi += 1 / (ylo - hi)
        if i < 500:
            Q_lo += 1 / (arb("1.002005") * i * i + arb("0.0041") - lo)
    c8 = arb("0.8105")
    for i in range(1001, 200000):
        Q_hi += 1 / (c8 * i * i - hi)
    Mt = 200000      # sum_{i >= Mt} 1/(c8 i^2 - hi) <= (1/(c8 (Mt - 1))) / (1 - hi/(c8 Mt^2))
    Q_hi += 1 / (c8 * (Mt - 1)) / (1 - hi / (c8 * Mt * Mt))
    Q_hi += arb("0.0025")
    x = (P_hi - Q_lo).upper(); y = (Q_hi - P_lo).upper()
    D = x if x > y else y
    th = (hi - lo).upper()
    s2 = ((th * D).exp() * D).upper()
    return D, th, s2


# ---------- C_Q for column 1 (Appendix C, middle rows): sup_{[3,y1]}|Q| <= C_Q min_{[y1,3.5]}|Q| ----------
CQ = 2.5825

res = {}
rest = {}
out = []
for j in range(1, KM + 1):
    K = Kpref(j); Khi = arb(float(K.upper()))
    DUMP['K'][j] = [float(K.lower()), float(K.upper())]
    sec = arb(0); sec2 = arb(0); terms = []
    for k in range(1, KM + 1):
        first = 2 * arb(Th[k]) * arb(Ub[j - 1, k - 1])
        if k == j:
            lo, hi = (3.0, xr[1][1]) if j == 1 else (float(j * j), xr[j][1])
            Ssum = diag_D(j, lo, hi)
            th_hi = xr[j][1] - lo
            s2 = arb(math.exp(th_hi * Ssum) * Ssum * 1.000001)     # sup |R_j'| = sup |R_j| |P - Q|, |R_j| <= exp(theta sup|P-Q|) (R_j(y_j) = 1)
            Db, thb, s2b = diag_D_ball(j)
            assert s2 >= s2b, ("diagonal: float value below the ball bound", j)
            DUMP['diag'][j] = dict(Delta_ball=float(Db.upper()), theta_ball=float(thb.upper()), s_jj_ball=float(s2b.upper()),
                                   s_jj_used=float(s2.upper()))
            print("DIAG j=%2d  Delta_j <= %.9f  theta_hi = %.9f  s_jj <= %.9f (ball)  value used %.9f" % (
                j, float(Db.upper()), float(thb.upper()), float(s2b.upper()), float(s2.upper())), flush=True)
        elif k == 1:
            R35 = abs(CB.Rj(j, CB.tdata(AD(arb("3.5")), 1), AD(arb("3.5"))).v)
            DUMP['R35'][j] = float(R35.upper())
            s2 = arb(CQ) * arb(float(R35.upper())) / (arb("3.5") - arb(xr[1][1]))
            DUMP['s2_1'][j] = float(s2.upper())
        else:
            s2 = s2_off(j, k)
            DUMP['S2L']['%d,%d' % (j, k)] = float(s2.upper())
        second = arb(Th[k]) ** 2 / cmin * s2
        sec = sec + first; sec2 = sec2 + second
        terms.append((k, up(first), up(second)))
    # ---------- far columns k >= 21 ----------
    xj = arb(float(CB.node(j)["xj"].v.upper()))
    DUMP['xjhi'][j] = float(xj.upper())
    coef = pi ** 4 / 2 * Khi * r_hi * r_hi * (1 + delta)
    def Hh(t):
        return coef * t / ((t - 1) * (t - 3) * (t - xj))
    def xlo(k):
        vk = arb(k) - arb("0.01")
        q = pi * u0 * vk / 2
        return vk * vk * (q.sin() / q) ** 2
    F1 = arb(0)
    for k in range(21, K1 + 1):
        F1 = F1 + (arb("4.0087") * k * k + 2 * arb(E(k))) * Hh(xlo(k) - 1)
    X1 = xlo(K1)
    # cells 21..K1 lie in x_k + 1 <= n/2 (L-I): v_k <= v_20 + (k - 20)(1 + 1.002 u0) and theta/2 < pi/4 (as left far-column theorem)
    vK1 = arb(float(CB.node(KM)["vj"].v.upper())) + (K1 - KM) * (1 + arb("1.002") * u0)
    assert float((pi * u0 * vK1 / 2).upper()) < 0.7853
    assert float(X1.lower()) > 1.5e5
    # tail k > K1 (x_k + 1 <= n/2): weight <= 4.9461 x_k + 8.13 (k^2 <= x_k/0.8105), Hhat(x-1) <= 1.003 coef/x^2, gaps >= sqrt(2 x_{k-1}),
    # x_k/x_{k-1} <= 1.006  =>  sum <= 1.003 * int_{X1}^inf g(t)/sqrt(2t) dt, g = coef*1.003*(4.9461 + 8.13/X1)/t
    F2 = arb("1.003") * coef * arb("1.003") * (arb("4.9461") + arb("8.13") / X1) * 2 / (arb(2).sqrt() * X1.sqrt())
    # end region x_k + 1 > n/2: w <= 1/2, G* <= 1.0021 pi^3 K r^2(1+d) sqrt(n)(n/2-1)^(-3/2)(n-t)^(-1/2), Phi* <= (1+1e-4)/(2u sqrt(n/2)(n-t)^(1/2)),
    # n - t >= p^2 (p <= 20), >= 0.8105 p^2 - 1.004 (p > 20), p = N - k;  c * (...) <= 1/2 * 1.0021 pi^3 K r^2 (1+d) * 1.0002 * 2 u/nu^(3/2) * SE  (c/(u n^1.5) <= u, sqrt(n) (n/2-2)^-1.5 / sqrt(n/2) <= 4.0001/n^1.5)
    SE = sum(1.0 / (p * p) for p in range(1, 21)) + sum(1.0 / (0.8105 * p * p - 1.004) for p in range(21, 400000)) + 1.0 / (0.8105 * 399999)
    F3 = arb("0.5") * arb("1.0021") * pi ** 3 * Khi * r_hi * r_hi * (1 + delta) * arb("1.0002") * 2 * u0 / nu_lo ** arb("1.5") * arb(SE * 1.000001)
    tot = sec + sec2 + F1 + F2 + F3
    res[j] = tot
    rest[j] = sec2 + F1 + F2 + F3
    DUMP['rows'][j] = dict(first=up(sec), second=up(sec2), F1=up(F1), F2=up(F2), F3=up(F3), tot=up(tot))
    out.append("j=%2d K<=%.5f  c r_j <= %.4f  [section first-order %.4f, second-order %.4f; far: cells 21..%d %.4f, tail %.4f, end %.2e]  c r_j / j = %.3f"
               % (j, up(Khi), up(tot), up(sec), up(sec2), K1, up(F1), up(F2), up(F3), up(tot) / j))
    print(out[-1], flush=True)
    big = sorted(terms, key=lambda z: -(z[1] + z[2]))[:4]
    print("      largest section terms (k, 2 Th_k Ub_jk, Th_k^2 s2/998): " + "; ".join("(%d, %.3f, %.3f)" % z for z in big), flush=True)
print("max_j c r_j = %.4f ; max_j c r_j / j = %.4f ; (%.0fs)" % (max(up(v) for v in res.values()), max(up(res[j]) / j for j in res), time.time() - t0))
for j in range(1, KM + 1):
    print("CRL %d %.6f" % (j, up(res[j])))

# ======================= signed residual of rows 1..4 and the centring shift delta =======================
# c rhat_j(y) = sum_k c D_jk,  c D_jk in sigma_k 2 [cth_lo, cth_hi] (I_inf_jk - delta_jk +- eps_jk) +- c th_k^2 s2_jk   (k <= 20),
# far part k >= 21 absolute (as above).  Two-sided c theta_k: k = 1: [0.998 * 14.5172, 14.6553] (sliver-width box of theta1.py, c/(c+2) >= 0.998);
# k >= 2: [max(0.998 R_lo, node-shift lemma lower), min(R_hi, Th_k)], R = tail-box enclosure of (x_k - k^2)/u (tail_quantities of pin_model),
# node-shift lemma lower: x_k >= t0_k, c k^2 (lambda_k - 1) >= 0.999 k^2 (2 - 0.8243 k^2/999).
ok_, vb2, info2 = R.tail(M, u0f, verbose=False)
TQ = R.tail_quantities(M, vb2, info2)
wtb = TQ["wc"][2] / (1 - 2 * arb(0).union(u0))
cth = {1: (0.998 * float(wtb.lower()), float(wtb.upper()))}
for k in range(2, KM + 1):
    Rk = TQ["F%d" % k][1]
    lo = max(0.998 * float(Rk.lower()), 0.999 * k * k * (2 - 0.8243 * k * k / 999))
    hi = min(float(Rk.upper()), Th[k])
    cth[k] = (lo, hi)
DUMP['cth'] = {k: list(cth[k]) for k in cth}
print("two-sided c theta_k: " + " ".join("%d:[%.3f,%.3f]" % (k, cth[k][0], cth[k][1]) for k in (1, 2, 3, 4, 5, 10, 20)))
signed = {}
for j in range(1, 5):
    acc = arb(0); absrest = arb(0)
    for k in range(1, KM + 1):
        a = arb(I[j - 1, k - 1]) - (1 if j == k else 0) + arb("0 +/- %.17g" % (Eps[j - 1, k - 1] * (1 + 1e-12)))
        tb = arb(cth[k][0]).union(arb(cth[k][1]))
        acc = acc + (-1) ** (k - 1) * 2 * tb * a
    # remainders (absolute): second order and far, recomputed as in the main loop
    signed[j] = acc
crh = {}
for j in range(1, 5):
    lo = float(signed[j].lower()) - up(rest[j]); hi = float(signed[j].upper()) + up(rest[j])
    crh[j] = max(abs(lo), abs(hi))
    print("row %d: c rhat_j(y) in [%.4f, %.4f]  (signed first-order section sum [%.4f, %.4f], absolute rest %.4f: second order + far)  => c|rhat_j| <= %.4f"
          % (j, lo, hi, float(signed[j].lower()), float(signed[j].upper()), up(rest[j]), crh[j]))
# |N^-1| (4x4 own-cell matrix N(c) in N(inf) +- eps, arb interval inverse)
from flint import arb_mat
ctx.prec = 100
Nb = arb_mat(4, 4, [arb(float(I[a, b])) + arb("0 +/- %.17g" % Eps[a, b]) for a in range(4) for b in range(4)])
Ninv = Nb.inv()
NA = [[float(abs(Ninv[a, b]).abs_upper()) for b in range(4)] for a in range(4)]
print("|N^-1| <= " + str([[round(x, 4) for x in row] for row in NA]))
cdel = [0.5 * sum(NA[a][b] * crh[b + 1] for b in range(4)) for a in range(4)]
print("c|delta_k| <= " + " ".join("%.4f" % x for x in cdel) + "   room c theta_k >= " + " ".join("%.3f" % cth[k][0] for k in range(1, 5)))
for k in range(1, 5):
    print("  cell stay / wall room for row %d: c theta_k - c|delta_k| >= %.4f (must exceed c b_k)" % (k, cth[k][0] - cdel[k - 1]))
# centring term of the left rows j = 5..20: c|cen_j| <= 2 sum_{k<=4} Ub_jk c|delta_k|
for j in range(5, KM + 1):
    cen = 2 * sum(Ub[j - 1, k - 1] * cdel[k - 1] for k in range(1, 5))
    print("CEN %d %.6f   c r_j + c|cen_j| <= %.4f" % (j, cen, up(res[j]) + cen))
# middle rows (21 <= j <= c-20): |Rbar_j(3)| <= 0.065974 (Lemma SLIVER), |Rbar_j(a_k)| <= 1.03235 F_jk <= 1.03235 (1/(2 k^2 0.99999) + 1/(2 (357 - 16.1)))
cmid = 2 * (0.065974 * cdel[0] + 1.03235 * sum((0.5 / (k * k * 0.99999) + 0.5 / (357 - 16.1)) * cdel[k - 1] for k in range(2, 5)))
print("CENMID c|cen_j| <= %.6f for every middle row" % cmid)

DUMP['cdel'] = cdel; DUMP['crh'] = crh; DUMP['Ninv'] = NA
if len(sys.argv) > 4: json.dump(DUMP, open(sys.argv[4], 'w'), indent=0)
