#!/usr/bin/env python3
"""Sliver part F^sl_m of the right-row residuals (Computation 'right residual table', Appendix C), from the bound that
Appendix B proves (Theorem 'far columns of the right rows', group P2, scaled form).

For every u <= u0B = 1e-3:  int_3^4 |R_{c+1-m}| <= P2(u) := u^2 C_m (1 + ln(A1/u)),  C_m = K d1 d2 / (2 sig3 g0),
all constants built with u0B = 1e-3 (balls valid for every u <= 1e-3).  Hence for u <= u* = 1/2000 (every c >= 1998)
  c * 2 * P2(u) <= 2 u* C_m (1 + ln(A1/u*)) =: F^sl_m   (u (1 + ln(A1/u)) is increasing in u),
  int_3^4 |R| <= P2(u*) for every u <= u*.
Also the constant of the diagonal bound of Appendix C with the factor 1.0015 (>= kappa_1 = 1.001407 of Computation 'diagonal'):
  T * (1/T) e^{lam/T} (lam + 1.0015 pi^2/6), lam = 1.001 + 10.3/T, at T = 356.
Arithmetic: python-flint ball arithmetic at 200 bits; upper ends rounded up to the next double.
Usage: python3 right_sliver.py          (writes output/sliver.json; also prints; input none besides ../shared/lib)
Prints: the constants d1, d2, sig3, A1; per row m = 1..20 the values K_R, P2(1e-3), P2(1/2000), F^sl_m; the diagonal constant.
"""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
HERE = os.path.dirname(os.path.abspath(__file__))
from left_setup import setup as setupL
from mirror_model import ModelR, tail, ConvR
from flint import arb, ctx

ctx.prec = 200
u0 = arb(1) / 1000          # B's u0
us = arb(1) / 2000          # u* (every c >= 1998)
pi = arb.pi()
lo = lambda x: arb(x.lower())
hi = lambda x: arb(x.upper())
sinc = lambda z: z.sin() / z
fup = lambda x: math.nextafter(float(x.upper()), math.inf)
delta = arb("1.01e-5")

M, m, vb, CB, CZ = setupL(20, 1.0 / 1000)
Xlo = lo(CB.X.v)
MRm = ModelR(20)
ok, vbR, info = tail(MRm, 1.0 / 1000, verbose=False)
assert ok
V0, uint, tau = info["V0"], info["uint"], info["tau"]
Vb = [MRm.var(i, V0[i] + uint * vbR[i]) for i in range(MRm.m)]
CR = ConvR(MRm, Vb, MRm.var(MRm.m, uint), tau)
XhiR = hi(CR.X.v)
r_hiR = 1 + XhiR * u0 * u0
e_lo, e_hi = lo(CB.e.v), hi(CB.e.v)
z0 = pi * u0
A0 = z0.asin() / z0
bq = 3 ** arb("0.5") * sinc(pi * u0 / 2) / (1 + (pi * u0 / 2) ** 2).sqrt()
Q = pi * max(hi(2 * A0 - e_lo), hi(e_hi - bq))
d1 = XhiR * XhiR * u0 * u0 + r_hiR * Q * Q
d2 = XhiR * XhiR * u0 * u0 + r_hiR * (pi * (2 * A0 + e_hi)) ** 2
sig3 = pi * bq * sinc(2 * pi * u0 * A0)
D2lo = (pi * (bq + e_lo)) ** 2 * sinc(pi * u0 * (2 * A0 + e_hi) / 2) ** 2
XloR = min(Xlo, lo(CR.X.v))
lam0 = u0 / 2 + (1 + XhiR * u0 * u0 / 2) * (1 / XloR + u0 * u0 * XhiR / D2lo)
A1 = pi * pi * lam0 / sig3
assert A1 > us
print("B constants (u0 = 1e-3): d1 <= %.6f d2 <= %.4f sig3 >= %.6f A1 <= %.6f" % (fup(d1), fup(d2), float(sig3.lower()), fup(A1)))
out = {"Fsl": {}, "P2us": {}, "P2u0": {}, "C": {}}
for mm in range(1, 21):
    nd = CR.node(mm)
    yp = hi(nd["vj"].v)
    K = hi((nd["Nj"] * (CR.nu - CR.u * CR.u * (nd["vj"] + 1)) * (CR.nu - CR.u * CR.u * (nd["vj"] + 3)) / (4 * nd["phiR"] * CR.r * CR.r * CR.r * CR.r * nd["Pm"])).v)
    g0 = 4 / pi ** 2 - u0 * u0 * (yp + 4)
    C = K * d1 * d2 / (2 * sig3 * g0)
    P2u0 = u0 * u0 * C * (1 + (A1 / u0).log())
    P2us = us * us * C * (1 + (A1 / us).log())
    Fsl = 2 * us * C * (1 + (A1 / us).log())
    out["Fsl"][mm] = fup(Fsl); out["P2us"][mm] = fup(P2us); out["P2u0"][mm] = fup(P2u0); out["C"][mm] = fup(C)
    print("m=%2d K_R<=%.6f  P2(1e-3) <= %.4e (B:comp:far)  P2(1/2000) <= %.4e  F^sl_m = c-scaled 2 P2 <= %.5f" % (mm, fup(K), fup(P2u0), fup(P2us), fup(Fsl)), flush=True)
# Part C diagonal constant with 1.0015
T = arb(356); lam = arb("1.001") + arb("10.3") / T
dg = (lam / T).exp() * (lam + arb("1.0015") * pi ** 2 / 6)
dg2 = (lam / T).exp() * (lam + arb("1.001407") * pi ** 2 / 6)
out["diagC_1.0015"] = fup(dg); out["diagB_1.001407"] = fup(dg2)
print("Part C diagonal: e^{lam/T}(lam + 1.0015 pi^2/6) at T=356 <= %.6f (<= 2.69: %s); with kappa_1 = 1.001407: %.6f" % (fup(dg), fup(dg) <= 2.69, fup(dg2)))
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "output", "sliver.json"), "w"), indent=0)
print("written output/sliver.json")
