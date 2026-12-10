#!/usr/bin/env python3
"""Weighted far sums of the left rows j = 1..20 (Computation 'weighted far sums of the left rows', Appendix D).

Bounds of sum_{k >= 21} v_k Mbar_jk with the unnormalised zone weights k^q for q in {0, 5/4, 3/2} (v_k <= (min(k, N-k)/L)^q): the
far routine of the left-row residual program (../layer-left-rows) with the dipole weight 4.0087 k^2 + 2E(k) replaced by k^q:
  F1'(q) = sum_{k=21..K1} k^q Hhat(xlo(k) - 1)          (cells 21..K1 individually, Hhat the cell envelope)
  F2'(q) = tail k > K1: 1.003 coef 1.003 0.8105^(-q/2) int_{X1}^inf t^(q/2-2)/sqrt(2 t) dt     (gaps >= sqrt(2 x))
  F3'(q) = end region x_k + 1 > n/2 (mirror index p = N - k): 2 * (dipole bound with w = 1/2), c-free, with the p-sum
           sum_p min(1, (p/Lmin)^q) / (0.8105 p^2 - 1.004) in floating point up to p < 4e5 plus the tail 1/(0.8105 * 399999),
           relative margin 1e-6.
Arithmetic: python-flint ball arithmetic (upper ends); the end-region p-sums in double precision with the stated margin.
Usage: python3 weighted_far.py den K1 NS        (the note's run: 2000 450 16; NS is accepted and unused)
Prints: per row j one line with F1, F2, F3 for the three weights, then the lines 'FARQ j q F1 F2 F3' (F3 divided by den) that
the least-fixed-point program reads (q = 1.25).
"""
import sys, os, time, re, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
from left_setup import setup
from pin_model import *
import pin_model as R
from flint import arb, ctx
import numpy as np
den = int(sys.argv[1]); K1 = int(sys.argv[2]); NS = int(sys.argv[3])
KM = 20
u0 = arb(1) / den; u0f = 1.0 / den
pi = arb.pi()
M, m, vb, CB, CZ = setup(KM, u0f)
Xhi = arb(float(CB.X.v.upper())); r_hi = 1 + Xhi * u0 * u0
nu_lo = 4 / (pi * pi)
delta = arb("1.1e-5")
up = lambda x: float(x.upper()) if isinstance(x, arb) else float(x)
cmin = den - 2
Lmin = math.sqrt(cmin) / 2
def E(k):
    return 4.0386 / (1 - 3.01232 / (k * k))
def Kpref(j):
    nd = CB.node(j)
    if j == 1:
        return (nd["Nj"] * (nd["xj"] - 1) * nd["wt"] / (4 * nd["phi3"] * nd["A3B3"])).v
    return (nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) / (4 * nd["phi"] * nd["Bmp"])).v
pi_ = math.pi
out = {}
for j in range(1, KM + 1):
    K = Kpref(j); Khi = arb(float(K.upper()))
    xj = arb(float(CB.node(j)["xj"].v.upper()))
    coef = pi ** 4 / 2 * Khi * r_hi * r_hi * (1 + delta)
    def Hh(t):
        return coef * t / ((t - 1) * (t - 3) * (t - xj))
    def xlo(k):
        vk = arb(k) - arb("0.01")
        q = pi * u0 * vk / 2
        return vk * vk * (q.sin() / q) ** 2
    X1 = xlo(K1)
    row = {}
    for q in (0.0, 1.25, 1.5):
        F1 = arb(0)
        for k in range(21, K1 + 1):
            F1 = F1 + arb(k) ** arb(q) * Hh(xlo(k) - 1)
        # tail: int_{X1}^inf (x/0.8105)^(q/2) 1.003 coef / x^2 / sqrt(2x) dx = 1.003 coef 0.8105^(-q/2) /sqrt2 * X1^(q/2 - 3/2 + ... )
        # exponent: x^(q/2 - 2 - 1/2) = x^(q/2 - 5/2); int = X1^(q/2 - 3/2) / (3/2 - q/2)
        e = arb(q) / 2 - arb(3) / 2
        F2 = arb("1.003") * coef * arb("1.003") * arb("0.8105") ** (-arb(q) / 2) / arb(2).sqrt() * X1 ** e / (-e)
        # end region (x_k + 1 > n/2): the left-row program's F3 is the c-scaled dipole sum with c*w <= c/2; entry sum with weight min(1,(p/L)^q) <= min(1,(p/Lmin)^q):
        #   sum_p A_p min(1, ..) = (2/c) * F3_unit * sum_p min(1,(p/Lmin)^q)/(0.8105p^2-1.004) / SE_1 ; c-scaled (times c): 2 * F3_unit * ratio
        SE1 = sum(1.0 / (p * p) for p in range(1, 21)) + sum(1.0 / (0.8105 * p * p - 1.004) for p in range(21, 400000)) + 1.0 / (0.8105 * 399999)
        SEq = sum(min(1.0, (p / Lmin) ** q) / (p * p if p <= 20 else (0.8105 * p * p - 1.004)) for p in range(1, 400000)) + 1.0 / (0.8105 * 399999)
        F3unit = arb("0.5") * arb("1.0021") * pi ** 3 * Khi * r_hi * r_hi * (1 + delta) * arb("1.0002") * 2 * u0 / nu_lo ** arb("1.5") * arb(SE1 * 1.000001)
        # F3unit = c * sum_p (1/2) A_p  (dipole bound w <= 1/2)  =>  sum_p A_p = 2 F3unit / c ;  with weights: 2 F3unit/c * SEq/SE1
        F3 = 2 * F3unit * arb(SEq / SE1 * 1.000001)      # this is c * sum_p v_p A_p  (c-scaled)
        row[q] = (up(F1), up(F2), up(F3) / float(den))   # F3 c-scaled; divide by c(=den) to get the unscaled sum, at cmin
    out[j] = row
    print("j=%2d q=0: F1 %.5f F2 %.2e F3(unscaled at cmin) %.2e | q=1.25: F1 %.5f F2 %.2e F3 %.2e | q=1.5: F1 %.5f F2 %.2e F3 %.2e" % (
        j, *row[0.0], *row[1.25], *row[1.5]), flush=True)
for j in range(1, KM + 1):
    r = out[j]
    for q in (0.0, 1.25, 1.5):
        print("FARQ %d %.2f %.8f %.8f %.8e" % (j, q, *r[q]))
