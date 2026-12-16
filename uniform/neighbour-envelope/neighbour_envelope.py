#!/usr/bin/env python3
"""Neighbour envelope constants (Lemma 'neighbour envelope', Appendix B): for the cell [q, q+1] of the mirror variable v = n - t next to the
wall (column p, q = p^2 - 1, p = 1..5) and every row j with x_j >= 440.8 (21 <= j <= c-20),
   int_cell |R_j| <= C_q s_j,  s_j = x_j/n,  C_q = 2 f E (Xb/(Xb - q - 1)) A_q / sinc(a_max),
   A_q = int_q^{q+1} sup_{z in [Psi_lo(v), Psi_hi(v)]} |sin z|/z dv,  Psi_lo = pi (1-eps) sqrt(v),  Psi_hi = pi (1+1e-5) sqrt(v).
Inputs (constants of the lemma): f = 1.0046244, E = 1 + 1e-5, Xb = 440.8, eps = 1 - (N/(N+1))(1 - 5e-7) with N = c+1 >= 1999 (u <= 1/2000).
Arithmetic: python-flint balls, 100 bits; A_q is an upper sum over NS pieces of width 1/NS (sup |sin| over the hull of z divided by
inf z). A second implementation is neighbour_envelope_2.py.
Usage: python3 neighbour_envelope.py [NS]      (the note's run: 4000)
Prints per p = 1..5 the upper bounds A_q and C_q (6 digits, rounded up: up6 below).
"""
import sys, math
from flint import arb, ctx
ctx.prec = 100
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
pi = arb.pi()
eps = 1 - arb(1999) / 2000 * (1 - arb("5e-7"))
f = arb("1.0046244"); E = arb(1) + arb("1e-5"); Xb = arb("440.8")
amax = 2 * (arb(26) / arb("1.62e6")).sqrt().asin()   # a = 2 asin sqrt(v/n); v <= 25 (column 5), n >= 1.62e6 (c >= 1998)
sincamax = amax.sin() / amax


def up6(x):
    """an upper bound of the ball x, rounded up at the 6th decimal"""
    return math.ceil(float(x.upper()) * 1e6 * (1 + 1e-12)) / 1e6


def A(q):
    acc = arb(0)
    for i in range(NS):
        vlo = arb(q) + arb(i) / NS
        vhi = arb(q) + arb(i + 1) / NS
        zlo = pi * (1 - eps) * vlo.sqrt()
        zhi = pi * (1 + arb("1e-5")) * vhi.sqrt()
        zz = zlo.union(zhi)
        if zlo > 0:
            acc = acc + (abs(zz.sin()) / zlo) / NS
        else:
            acc = acc + arb(1) / NS          # |sin z|/z <= 1
    return acc


if __name__ == "__main__":
    for p in range(1, 6):
        q = p * p - 1
        Aq = A(q)
        C = 2 * f * E * (Xb / (Xb - q - 1)) * Aq / sincamax
        print("p=%d q=%d A_q <= %.6f  C_q <= %.6f" % (p, q, up6(Aq), up6(C)), flush=True)
