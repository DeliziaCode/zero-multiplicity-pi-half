#!/usr/bin/env python3
"""Sliver cell [3,4]: enclosure of |I_j1(c) - I_j1(inf)| <= EPS_j for every column j >= 2 (Appendix B).

I_j1(c) = int_3^4 R_j dt, for every real u in (0, u0], tau in [0,1]. Split t = 3 + delta:
  outer, t in [3+delta, 4]: mean value in (V, u) at fixed t (phase k = 0: sin 2Phi = sin(pi v + 2 u F(v)), valid for p = v - e > 0);
  inner (finite c), t in [3, 3+delta]: crude absolute bounds, zone A (z = (v-b)/u in [0, ZA], |sin Delta| <= z sup|Delta_z|)
    and zone B (p = v - e in (0, PB], sigma = u/p <= SA, |sin| <= 1);
  inner (limit): integral of |density_j| over [sqrt 3, sqrt(3+delta)].
Usage: python3 sliver_cell.py K0 den NS delta
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import left_diag as C2
from left_diag import Conv2, DT
import hyperdual as J
from pin_model import *
import pin_model as R
from left_setup import setup
import safe_atan


def hullv(x):
    return x.v if isinstance(x, AD) else x.a.v


def tprime_ball(CB, v):
    """t'(v) and t(v) for v an AD constant ball: t(v) = nu pi^2 v^2 sinc^2(pi v u/2)/4"""
    L = CB.lifted()
    vD = DT(AD(v), AD(arb(1)))
    sc = J.sincA(PI * vD * L["u"] / 2)
    t = L["nu"] * PI * PI * vD * vD * sc * sc / 4
    return t.a.v, t.b.v


def zone_A(CB, j, ZA, nsub):
    """upper bound of int_{t in [3, 3+u D ZA]} |R_j| dt  /  (as ball, u in [0,u0]); returns (bound for u<=u0)"""
    L = CB.lifted()
    u, nu, e, X, r = CB.u, CB.nu, CB.e, CB.X, CB.r
    Y = CB.V[1]
    b = CB.b
    nd = CB.node(j)
    pref = nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) / (4 * nd["phi"] * nd["Bmp"])
    tot = arb(0)
    for s in range(nsub):
        za = arb(ZA) * s / nsub
        zb = arb(ZA) * (s + 1) / nsub
        zint = za.union(zb)
        z0b = arb(0).union(zb)
        # Delta_z over [0, zb]
        zD = DT(AD(z0b), AD(arb(1)))
        uL, bL, eL, XL, YL = L["u"], DT(b), L["e"], L["X"], DT(Y)
        v = bL + uL * zD
        phat = zD - YL / PI
        Dl = PI * (1 + uL) * uL * zD + 2 * safe_atan.atanA(CB.M.Kf(XL, PI * phat, uL)) + 2 * safe_atan.atanA(CB.M.Kf(XL, YL, uL)) \
            - 2 * uL * (CB.M.term(XL, v + eL, uL) - CB.M.term(XL, bL + eL, uL))
        Dz = Dl.b.v
        supD = max(abs(float(Dz.lower())), abs(float(Dz.upper())))
        supD = arb(supD) * (1 + arb("1e-12"))
        # t' hull over v in [b, b + u zb]
        vv = b.v + u.v * z0b
        tv, tp = tprime_ball(CB, vv)
        tpl, tpu = tp, tp
        # quantities at v over the sub-interval [za, zb]
        vs = AD(b.v + u.v * zint)
        phs = AD(zint) - Y / PI
        p = u * phs
        sc = R.sincA(PI * u * u * phs / 2)
        bq = r * PI * PI * phs * phs * sc * sc + X * X
        Bp2 = CB.Bq(p + 2 * e)[0]
        tt = tprime_ball(CB, b.v + u.v * zint)[0]
        sv = R.sincA(PI * vs * u)
        supX = supD if s == 0 else min(supD, arb(1) / za)
        num = bq.v * Bp2.v * supX
        den = tp * PI * vs.v * sv.v * (tt - 1) * (tt - nd["xj"].v)
        q = abs(pref.v) * num / abs(den) if False else None
        # absolute value bound via upper endpoints of |.|
        def ab(x):
            return arb(float(x.abs_upper()))
        val = ab(pref.v) * ab(num) / (abs(den).lower() if float(abs(den).lower()) > 0 else arb(1e-300))
        tot = tot + (zb - za) * u.v * tp * u.v * val if False else tot + (zb - za) * ab(tp) * ab(u.v) * ab(u.v) * val
    return tot


def zone_B(CB, j, PB, SA):
    u, e, X, r = CB.u, CB.e, CB.X, CB.r
    Y = CB.V[1]
    b = CB.b
    nd = CB.node(j)
    pref = nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) / (4 * nd["phi"] * nd["Bmp"])
    pint = arb(0).union(PB)
    sig = arb(0).union(SA)
    vv = e.v + pint
    vfull = b.v.union(vv)
    tvv, tpp = tprime_ball(CB, vfull)
    tt = arb(3).union(tprime_ball(CB, vv)[0])
    sc = R.sincA(PI * u * AD(pint) / 2)
    bq = r * PI * PI * sc * sc + X * X * sig * sig
    Bp2 = CB.Bq(AD(pint) + 2 * e)[0]
    vs = AD(vfull)
    sv = R.sincA(PI * vs * u)
    # D_b = hull of t' over v in [b, e + PB]
    num = bq.v * Bp2.v
    den = tpp * PI * vs.v * sv.v * (tt - 1) * (tt - nd["xj"].v)
    ab = lambda x: arb(float(x.abs_upper()))
    S = ab(pref.v) * ab(num) / arb(float(abs(den).lower()))
    return S * ab(tpp) * PB * PB / 2, tt


def lim_inner(j, delta):
    w1 = (arb(3) + delta).sqrt()
    wd = w1 - arb(3).sqrt()
    Smax = arb(1) if j == 2 else 1 / (PI * (arb(j) - arb("1.75")))
    return 4 * arb(j) ** 2 * (arb(j) ** 2 - 1) / ((arb(j) ** 2 - 3) * 2 * (arb(3).sqrt() + j)) * Smax * delta * wd


def run(K0, u0, NS, delta, ZA=20, nsubA=20, verbose=True):
    M, m, vb, CB, CZ = setup(K0, u0)
    d = arb(delta)
    # Y box for zone A / sigma_A
    Yb = CB.V[1].v
    SA = 1 / (arb(ZA) - Yb.upper() / PI - arb("0.5"))
    # p_delta upper bound = v(3+delta) - b over the box
    td = AD(arb(3) + d)
    tdd = CB.tdata(td, 0)
    pdel = tdd["v"].v - CB.b.v
    PB = arb(float(pdel.abs_upper()))
    if verbose:
        print("Y in %s  sigma_A = %s  p_delta <= %s  (u0 = %g)" % (Yb.str(8), SA.str(6), PB.str(6), u0), flush=True)
    res = {}
    t0 = time.time()
    h = (arb(1) - d) / NS
    accR = {j: arb(0) for j in range(2, K0 + 1)}
    for s in range(NS):
        t = arb(3) + d + h * s + arb("0.5 +/- 0.5") * h
        tt = AD(t)
        tdB = CB.tdata(tt, 0)
        for j in range(2, K0 + 1):
            q = CB.Rdiag(2, tt) if (j == 2 and float(t.lower()) >= 3.9) else CB.Rj(j, tdB, tt)
            Rm = q.g[m]
            for i in range(m):
                Rm = Rm + q.g[i] * vb[i]
            accR[j] = accR[j] + h * Rm
    if verbose:
        print("outer done (%.0fs)" % (time.time() - t0), flush=True)
    for j in range(2, K0 + 1):
        EC = max(abs(float(accR[j].lower())), abs(float(accR[j].upper())))
        a = zone_A(CB, j, ZA, nsubA)
        bb, _ = zone_B(CB, j, PB, SA)
        li = lim_inner(j, d)
        eps = u0 * EC + float((a * u0 / u0).abs_upper()) * 0 + float(a.abs_upper()) * 0 + float(a.abs_upper()) + float(bb.abs_upper()) + float(li.abs_upper())
        # note: 'a' already contains u^2 -> with u = u0 ball it is the absolute bound
        res[j] = dict(EC=EC, A=float(a.abs_upper()), B=float(bb.abs_upper()), L=float(li.abs_upper()), eps=eps)
        if verbose:
            print("j=%d  E_C=%.5g (u0 E_C=%.4g)  zoneA<=%.3g  zoneB<=%.3g  limit-inner<=%.3g   EPS_j=%.5g  (EPS/u0=%.4g)" % (
                j, EC, u0 * EC, res[j]["A"], res[j]["B"], res[j]["L"], eps, eps / u0), flush=True)
    return res


if __name__ == "__main__":
    K0 = int(sys.argv[1]); den = int(sys.argv[2]); NS = int(sys.argv[3]); delta = float(sys.argv[4])
    run(K0, 1.0 / den, NS, delta)
