#!/usr/bin/env python3
"""Left cells of Lemma 'term bound' (Appendix B): for the columns k = 2..20 (cells W = [k^2, k^2+1]) of a middle row j,
an upper bound of sup_W g * E_1, with

  g(t)  = rho(t) / ((1 - 1/t)(1 - 3/t)),         rho(t) <= (1 - a/t)^2 + 1e-5/t  for t >= 4   (Proposition 'cell envelope'(d)),
  E_1   = sup_W Phi_phi / Phi_phi(phi_(j)),        a = sigma_eta n in [2.99995, 3.01221].

Proposition 'cell envelope'(a): Phi_phi > (c+1)/2 everywhere and Phi_phi <= (c+1)/2 + e(1+e/2)/(4r) (1/S_- + 1/S_+),
S_-+ = sin^2((phi -+ eta)/2), with e(1+e/2)/(4r) <= 1.2434 u^2. With s = t/n and sigma_eta = a/n,
S_- S_+ = (s - sigma_eta)^2 and S_- + S_+ = 2[s(1 - sigma_eta) + (1 - s) sigma_eta], so
  1/S_- + 1/S_+ = 2 n (t + a - 2 t a/n)/(t - a)^2 <= 2 n (t + a)/(t - a)^2      (t > a > 0),
and the excess is at most 2.4868 (u^2 n) (t + a)/(t - a)^2, with u^2 n = (u/sin(pi u/2))^2 + tau u^2 <= nu_hi :=
(2/pi)^2 / sinc^2(pi/4000) + 1/2000^2 for every u in (0, 1/2000], tau in [0, 1]. Hence, as c + 1 >= 1999,
  E_1 <= 1 + 2 * excess / 1999.
Every quantity is enclosed in python-flint ball arithmetic (128 bits, outward rounding) on NT x NA sub-boxes of
(t, a) in W x [2.99995, 3.01221]; sup g and sup excess are the largest upper ends. No monotonicity is used.
Usage: python3 left_cell_factor.py [NT NA]    (the note's run: 64 64)
Prints: per k the bounds of sup g, sup excess, E_1 and the product, the maximum over k, and the full left-cell factor
  max_k (sup g E_1) * f_j E_2 E_3 E_4 with the printed factor bounds of the lemma (layer value of E_3).
"""
import sys
from flint import arb, ctx

ctx.prec = 128
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 64
NA = int(sys.argv[2]) if len(sys.argv) > 2 else 64

pi = arb.pi()
u0 = arb(1) / 2000
x0 = pi * u0 / 2
nu_hi = ((2 / pi) / (x0.sin() / x0)) ** 2 + u0 * u0
A_LO, A_HI = arb("2.99995"), arb("3.01221")
EXC = arb("1.2434") * 2          # 2 * 1.2434: e(1+e/2)/(4r) <= 1.2434 u^2 times 2 n (t + a)/(t - a)^2
CP1 = arb(1999)                  # c + 1 >= 1999


def upper(x):
    return x.upper()


def bigger(x, y):
    return x if x > y else y


def cell(k):
    t_lo = arb(k * k)
    ht = arb(1) / NT
    ha = (A_HI - A_LO) / NA
    gmax = arb(0)
    emax = arb(0)
    for i in range(NT):
        t = t_lo + ht * i + arb("0.5 +/- 0.5") * ht
        assert t > 3.5      # the ball contains the sub-interval of W (t >= 4 there); a superset only enlarges the bound
        for m in range(NA):
            a = A_LO + ha * m + arb("0.5 +/- 0.5") * ha
            assert t - a > 0
            g = ((1 - a / t) ** 2 + arb("1e-5") / t) / ((1 - 1 / t) * (1 - 3 / t))
            ex = EXC * nu_hi * (t + a) / (t - a) ** 2
            gmax = bigger(gmax, upper(g))
            emax = bigger(emax, upper(ex))
    E1 = upper(1 + 2 * emax / CP1)
    prod = upper(gmax * E1)
    return gmax, emax, E1, prod


print("left_cell_factor: NT = %d, NA = %d, 128-bit balls; nu_hi = %s" % (NT, NA, upper(nu_hi).str(12, radius=False)))
print(" k   sup g <=        sup excess <=   E_1 <=           sup g * E_1 <=")
best = None
for k in range(2, 21):
    gmax, emax, E1, prod = cell(k)
    print("%2d   %s   %s   %s   %s" % (k, gmax.str(10, radius=False), emax.str(10, radius=False),
                                     E1.str(12, radius=False), prod.str(10, radius=False)), flush=True)
    if best is None or prod > best[1]:
        best = (k, prod)
k, mx = best
print("maximum over k = 2..20: sup g * E_1 <= %s at k = %d" % (mx.str(10, radius=False), k))
assert mx < arb("0.9950054"), "the bound 0.9950054 of the note fails"
print("check: maximum < 0.9950054 (the bound printed in Lemma 'term bound'): True")
# full left-cell factor with the printed factor bounds of the lemma: f_j <= 1.0046244, E_2 <= 1.0000196, E_3 <= 1.002007 (layer
# cells), E_4 <= 1.0252205
full = upper(arb("0.9950054") * arb("1.0046244") * arb("1.0000196") * arb("1.002007") * arb("1.0252205"))
print("0.9950054 * f_j E_2 E_3 E_4 <= %s < 1.03235: %s" % (full.str(10, radius=False), full < arb("1.03235")))
assert full < arb("1.03235")
