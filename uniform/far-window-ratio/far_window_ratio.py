#!/usr/bin/env python3
"""Envelope ratios (Lemma 'far window factor', Corollary 'amplitude bounds' (ii), Computation 'envelope ratios', Appendix B).
Ball arithmetic (python-flint, 200 bits); every printed number is a rounded-outward bound.
 (1) rho(T, a) = (T-1)^2 (T-3)(T-a) / (T (T-2)(T-4)(T-1-a)) at T = y_21^lo - 1 (u0 = 1/2000), a = y_20^hi (box u <= 1/2000).
     rho is decreasing in T (each of the factors 1 + 1/(T(T-2)), 1 + 1/(T-4), 1 + 1/(T-1-a) is) and increasing in a, so this
     is the maximum over every j <= 20 and every T >= y_21^lo - 1.
 (2) (1 - 2/n)^{-1} for n >= 1.62e6 (upper neighbour of the boundary column, s <= 1/2 + 1/n).
 (3) end constant: sup_{t >= n/2 - 3} t^{3/2}/((t-1)(t-3)(t-a)) * (n/2 - 1)^{3/2} <= ((n/2-1)/T)^{3/2} / ((1-1/T)(1-3/T)(1-a/T)),
     T = n/2 - 3, a = 401, n >= 1/sin^2(pi u0/2), u0 = 1/1000 (decreasing in n, so this bounds every u <= u0).
 (4) 4 u sqrt(n/2 - 2) <= 2 sqrt 2 sqrt(nu), nu = n u^2 <= nu_hi (box u <= 1/2000 and u <= 1/1000).
Usage: python3 far_window_ratio.py      (prints the four bounds, one line each)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
from left_setup import setup as setupL
from flint import arb, ctx

ctx.prec = 200
pi = arb.pi()


def sinc(z):
    return z.sin() / z


def hi(x):
    return arb(x.upper())


def lo(x):
    return arb(x.lower())


def upstr(x, d):
    import math
    v = x.upper()
    s = int(math.ceil(float((v * 10 ** d).upper())))
    while not (arb(s) >= v * 10 ** d):
        s += 1
    st = ("%d" % s).rjust(d + 1, "0")
    return st[:-d] + "." + st[-d:]


def lostr(x, d):
    import math
    v = x.lower()
    s = int(math.floor(float((v * 10 ** d).lower())))
    while not (arb(s) <= v * 10 ** d):
        s -= 1
    st = ("%d" % s).rjust(d + 1, "0")
    return st[:-d] + "." + st[-d:]


u2 = arb(1) / 2000
M, m, vb, CB, CZ = setupL(20, 1.0 / 2000)
a20 = hi(CB.node(20)["xj"].v)
nu_hi2 = hi(CB.nu.v)
w20lo = lo(CB.node(20)["vj"].v)
print("box u<=1/2000: y_20 <= %s, nu <= %s, w_20 >= %s" % (upstr(a20, 4), upstr(nu_hi2, 7), lostr(w20lo, 5)), flush=True)
v = arb(21) - arb("0.01")
y21 = v * v * sinc(pi * u2 * v / 2) ** 2
T = y21 - 1
print("y_21^lo (u0=1/2000) >= %s; y_21^lo - 2 >= %s" % (lostr(y21, 4), lostr(y21 - 2, 4)), flush=True)
rho = (T - 1) ** 2 * (T - 3) * (T - a20) / (T * (T - 2) * (T - 4) * (T - 1 - a20))
print("(1) rho_max = rho(y_21^lo - 1, y_20^hi) <= %s ; Lambda_f check 1.0287*1.3 = %s" % (upstr(rho, 9), arb("1.0287") * arb("1.3")), flush=True)
assert rho < arb("1.0287")
nmin = arb("1.62e6")
f2 = 1 / (1 - 2 / nmin)
print("(2) (1-2/n)^{-1} <= %s for n >= 1.62e6" % upstr(f2, 7), flush=True)
assert f2 < arb("1.0287")
for den in (1000, 2000):
    u0 = arb(1) / den
    n_lo = 1 / (pi * u0 / 2).sin() ** 2
    Tn = n_lo / 2 - 3
    a = arb(401)
    endc = ((n_lo / 2 - 1) / Tn) ** (arb(3) / 2) / ((1 - 1 / Tn) * (1 - 3 / Tn) * (1 - a / Tn))
    print("(3) u0=1/%d: sup_{t>=n/2-3} f(t)(n/2-1)^{3/2} <= %s" % (den, upstr(endc, 6)), flush=True)
    assert endc < arb("1.0021")
nu_hi1 = arb("0.4052864")
r4 = 2 * 2 ** arb("0.5") * nu_hi1.sqrt()
print("(4) 4u sqrt(n/2-2) <= 2 sqrt2 sqrt(nu) <= %s (nu <= 0.4052864)" % upstr(r4, 4), flush=True)
print("done", flush=True)
