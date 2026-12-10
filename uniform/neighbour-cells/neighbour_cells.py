#!/usr/bin/env python3
"""Neighbour cells (Computation 'neighbour cells', Appendix B): enclosure of the cell integrals
    I_{m,p} = int_{cell} R_m dv,   m = 1..K,
over the cell [q, q+1] of the mirror variable v = n - t next to the wall (column p, q = p^2 - 1; (q, kk) = (0,0), (3,2), (8,3),
(15,4), (24,5) for p = 1..5), for every u in (0, u0], u0 = 1/den, tau in [0,1], where R_m is the Lagrange basis function of the
right row c+1-m in mirror form (mirror_model.py).
Arithmetic: python-flint balls (outward rounding), the member box of the tail theorem of mirror_model.py/pin_model.py. The
u-range is cut into NP equal pieces and the enclosure is the hull over the pieces. For q = 0 the cell is cut into graded
sub-intervals (dyadic towards 0, NSUB per octave on [2^-12, 1/2], 2*NSUB on [1/2, 1]) and on [0, 2^-12] the bound
|sin psi| <= theta sup|G_theta| gives the contribution 'head'. The adjacent row (node inside or next to the cell) uses the
divided-difference form on the last DELTA of the cell. For q > 0 the cell is cut into 4*NSUB equal sub-intervals.
Usage: python3 neighbour_cells.py den K NSUB q kk NP [DELTAINV=16]
  the note's runs (den = 2000, K = 20, NP = 4):  2000 20 64 0 0 4 64;  2000 20 32 3 2 4 64;  2000 20 32 8 3 4 64;
  2000 20 32 15 4 4 64;  2000 20 32 24 5 4 64   (DELTAINV = 64: divided-difference form on the last 1/64 of the cell)
Prints one line  'NBR q= m= lo hi  head<=..'  per row m: the enclosure of I_{m,p} over the whole u-range (printed to 6 digits;
the note rounds these outward by 1e-5).
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
import mirror_model as MR
from mirror_model import *
from hyperdual import DT
from flint import arb, acb, ctx

den = int(sys.argv[1]); KM = int(sys.argv[2]); NSUB = int(sys.argv[3]) if len(sys.argv) > 3 else 16
Q0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0; KK = int(sys.argv[5]) if len(sys.argv) > 5 else 0
NP = int(sys.argv[6]) if len(sys.argv) > 6 else 1
DELTA = arb(1) / int(sys.argv[7]) if len(sys.argv) > 7 else arb(1) / 16   # the adjacent row uses the divided-difference form Rdiag only on the last DELTA of the cell (R_j form elsewhere, d = v_j - v >= DELTA)
u0f = 1.0 / den
t0 = time.time()
M = ModelR(KM); m_ = M.m
ok, vb, info = tail(M, u0f, verbose=False)
assert ok, "right tail failed"
V0, uint, tau = info["V0"], info["uint"], info["tau"]
def make_CR(ua, ub):
    ui = arb(ua).union(arb(ub))
    Vb_ = [M.var(i, V0[i] + ui * vb[i]) for i in range(m_)]
    uu_ = M.var(m_, ui)
    return ConvR(M, Vb_, uu_, tau)
CR = make_CR(arb(0), arb(u0f))
print("right box u0=1/%d ok (%.0fs)" % (den, time.time() - t0), flush=True)

D0 = arb(1) / 2 ** 12
if Q0 == 0:
    edges = [arb(0), D0]
    x = D0
    while x < arb(1) / 2:
        x2 = x * 2
        for i in range(1, NSUB + 1):
            edges.append(x + (x2 - x) * i / NSUB)
        x = x2
    for i in range(1, 2 * NSUB + 1):
        edges.append(arb(1) / 2 + arb(1) / 2 * i / (2 * NSUB))
else:
    edges = [arb(0)] + [arb(Q0) + arb(i) / (4 * NSUB) for i in range(4 * NSUB + 1)]
print("sub-intervals:", len(edges) - 1, flush=True)


def head_bound(mm):
    """sup |R_mm(v)| for v in [0, D0] (mirror cell 0), as an upper float"""
    nd = CR.node(mm)
    L = CR.lifted()
    # th at v = D0 (upper end): value ball
    td = CR.tdata(DT(AD(D0)), 0)
    thmax = td["th"].a.v
    thball = arb(0).union(thmax) if hasattr(arb(0), "union") else arb("0 +/- 1") * thmax
    u, nu, e, r = L["u"], L["nu"], L["e"], L["r"]
    thDT = DT(AD(thball), AD(arb(1)))
    G, Kp, Km = M.Gphase(thDT, e, u, r)
    supG = abs(G.b.v).upper()
    v = AD(arb(0).union(D0)) if hasattr(arb(0), "union") else AD(arb("0 +/- 1") * D0)
    dd = nd["vj"] - v
    rho1 = 1 - CR.u * CR.u * dd / (CR.nu - CR.u * CR.u * (v + 1))
    rho3 = 1 - CR.u * CR.u * dd / (CR.nu - CR.u * CR.u * (v + 3))
    sv = sincA(PI * CR.u * thball) if False else None
    # |R| <= Nj rho1 rho3 (Pm(v)/Pm_j) supG / (4 phiR pi sv d)   with sv >= its value at th = thmax (sinc decreasing on [0, pi])
    Pm_v = CR.Pm(thball, CR.u, CR.e, CR.r)
    svv = sincA(PI * CR.u * AD(thmax)) if True else None
    # numerators as arb via .v
    num = nd["Nj"] * rho1 * rho3 * (Pm_v / nd["Pm"]) * AD(supG)
    den_ = 4 * nd["phiR"] * PI * svv * dd
    q = num / den_
    return float(abs(q.v).upper())


res = {}
# pieces: CR per piece built once
CRS = [make_CR(arb(ip) * arb(u0f) / NP, arb(ip + 1) * arb(u0f) / NP) for ip in range(NP)]
for mm in range(1, KM + 1):
    tt = time.time()
    hull = None; hbmax = 0.0
    for ip in range(NP):
        CR = CRS[ip]
        hb = head_bound(mm) if Q0 == 0 else 0.0
        hbmax = max(hbmax, hb)
        acc = arb(0)
        for i in range(1, len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            vv = AD(arb(lo) + (arb(hi) - arb(lo)) * arb("0.5 +/- 0.5"))
            h = hi - lo
            if (Q0 == 0 and mm == 1 and lo >= 1 - DELTA) or (Q0 > 0 and mm * mm == Q0 + 1 and lo >= Q0 + 1 - DELTA):
                q = CR.Rdiag(mm, vv)
            else:
                q = CR.Rj(mm, KK, vv)
            acc = acc + h * q.v
        hv = arb(0, hb * float(D0.upper())) if Q0 == 0 else arb(0)
        acc = acc + hv
        hull = acc if hull is None else hull.union(acc)
    res[mm] = hull
    print("NBR q=%d m=%d %.6g %.6g   head<=%.3g  (%.0fs)" % (Q0, mm, float(hull.lower()), float(hull.upper()), hbmax * float(D0.upper()), time.time() - tt), flush=True)
