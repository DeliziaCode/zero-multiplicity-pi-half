#!/usr/bin/env python3
"""Diagonal constants (Lemma 'diagonal', Corollary 'diagonal window entry', Computation 'diagonal constants', Appendix B):
ball-arithmetic constants on the own cell I_j (d = 1) and on the three cells I_j-1, I_j, I_j+1 (d = 2), and the diagonal window
entry of a middle row.
Bound proved in the TeX:  max_{|t-y_j|<=d} |R_j'| <= e^{d(L_H+L')} (L_H + L' + kappa_d d a^2/3),
   L_H + L' <= (1.001 + 10.3/T)/T,  a^2 <= pi^2/(2T),  kappa_d = 1/(1 - d^2/(2T))  (from 1/x - cot x <= (x/3)/(1 - x^2/pi^2), |x| <= d a).
T times the bound = e^{d(1.001+10.3/T)/T} (1.001 + 10.3/T + kappa_d d pi^2/6): every factor decreases in T, so the value at T0 bounds every T >= T0.
Also checks the inputs: T^2 (1/(T(T-1)) + 3/(T(T-3))) <= 4.1, T^2 |(ln rho)'| <= 6.2, the L' coefficient <= 0.001, |Delta| <= d a < pi.
Usage: python3 diagonal_constants.py   (python-flint, 128 bits; prints upper bounds).
"""
from flint import arb, ctx
ctx.prec = 128
pi = arb.pi()
def up(x, nd=6):
    return "%.*f" % (nd, float(x.upper()) + 10.0 ** (-nd) * 0.5) if False else ("%.12g" % float(x.upper()))
out = []
def P(s):
    print(s, flush=True); out.append(s)

# (1) X-part: T^2 (1/(T(T-1)) + 3/(T(T-3))) = T/(T-1) + 3T/(T-3), decreasing in T
for T in (arb(356), arb(438)):
    v = T / (T - 1) + 3 * T / (T - 3)
    P("T=%s  T/(T-1)+3T/(T-3) <= %s  (<= 4.1: %s)" % (T.mid(), up(v), bool(v < 4.1)))
# (2) (ln rho)': rho = (1-A/t)^2 + E2(1-2s)/(2rt) + E2 A/(2r t^2) + E2^2/(16 r^2 t^2), E2 = eps^2 n <= 1.0023e-5, A = sigma_eta n <= 3.01221
#   |(ln rho)'| <= 2A/(t(t-A)) + [E2/2 + (E2 A + E2^2/8)/t]/(t-A)^2 ; T^2 times it is decreasing in t >= T
A = arb("3.01221"); E2 = arb("1.0023e-5")
for T in (arb(356), arb(438)):
    v = T * T * (2 * A / (T * (T - A)) + (E2 / 2 + (E2 * A + E2 * E2 / 8) / T) / (T - A) ** 2)
    P("T=%s  T^2 |(ln rho)'| <= %s  (<= 6.2: %s)" % (T.mid(), up(v), bool(v < 6.2)))
# (3) L' second term: |Phi_phiphi| phi'/Phi_phi <= 2*1.2434 (17.2^-3 + 19^-3) / (uN sqrt(t(n-t))),  uN >= 1999/2000, sqrt(t(n-t)) >= T
v = 2 * arb("1.2434") * (arb("17.2") ** -3 + arb(19) ** -3) * arb(2000) / 1999
P("L' coefficient (times 1/T) <= %s  (<= 0.001: %s)" % (up(v), bool(v < arb("0.001"))))
# (4) |Delta| <= d a <= d pi/sqrt(2T) < pi
for d, T in ((1, arb(356)), (2, arb(438))):
    v = d * pi / (2 * T).sqrt()
    P("d=%d T=%s  |Delta| <= %s < pi" % (d, T.mid(), up(v)))
# (5) the constant C_d(T0) = e^{d(1.001+10.3/T)/T} (1.001 + 10.3/T + kappa_d d pi^2/6)
def C(d, T):
    lam = arb("1.001") + arb("10.3") / T
    kap = 1 / (1 - arb(d * d) / (2 * T))
    return (d * lam / T).exp() * (lam + kap * d * pi * pi / 6), kap
for d, T in ((1, arb(356)), (1, arb("439.8")), (1, arb(440)), (2, arb(438)), (2, arb("438.8"))):
    c, kap = C(d, T)
    P("d=%d T=%s  kappa_d <= %s  T*max|R_j'| <= %s" % (d, T.mid(), up(kap), up(c)))
c1, _ = C(1, arb(356)); c2, _ = C(2, arb(438))
assert c1 < arb("2.69") and c2 < arb("4.35")
P("C_1 = 2.69 valid for T >= 356: %s ; C_2 = 4.35 valid for T >= 438: %s" % (bool(c1 < arb("2.69")), bool(c2 < arb("4.35"))))
# (6) diagonal window entry of a middle row: y_j >= 440.8, n - y_j >= 440.8
#   own cell (min(t,n-t) >= 439.8): |Rbar_j(a_j) - 1| <= int_{I_j}|R_j - 1| <= (2.69/439.8) * 1/2
#   neighbour cell (min(t,n-t) >= 438.8): |Rbar_j(a_j+-1) - 1| <= (4.35/438.8) * (dist + 1/2), dist = 1-theta_j resp. theta_j <= b_j
own = arb("2.69") / arb("439.8") / 2
nb15 = arb("4.35") / arb("438.8") * (arb("0.15") + arb("0.5"))
nb1 = arb("4.35") / arb("438.8") * arb("1.5")
P("own cell |Rbar_j(a_j)-1| <= %s" % up(own))
P("neighbour cell, b_j <= 0.15: <= %s ;  any neighbour cell (dist <= 1): <= %s" % (up(nb15), up(nb1)))
P("diagonal window entry m_jj <= %s (b_j <= 0.15), <= %s (b_j < 1); both <= 0.016: %s" % (up(max(float(own.upper()), float(nb15.upper())) and nb15), up(nb1), bool(nb1 < arb("0.016"))))
