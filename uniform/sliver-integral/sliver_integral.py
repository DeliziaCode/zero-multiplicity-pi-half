#!/usr/bin/env python3
"""Sliver integral (Lemma 'sliver', Computation 'sliver integral', Appendix B), written from the statement only.
Statement to certify: for every real u = 1/(c+2) in (0, u0] and every tau in [0,1],
   J(u) := int_3^4 D |sin 2Phi(theta)| / (u^3 sin(theta) (t-1)(t-3)) dt  <=  ZI   (the note's claim is ZI' = 3.0909),
so that int_3^4 |R_j| <= K_j * J / (x_j - 4) <= K_j * ZI / (x_j - 4) for every row with x_j > 4.
Model (definitions only): t = n sin^2(theta/2), n = nu2/u^2; eps = X u^2, r = 1 + eps; theta_b: n sin^2(theta_b/2) = 3;
eta = theta_b + Y u^2; Phi(theta) = (c+3) theta/2 + A(theta-eta) + A(theta+eta), A(psi) = atan2(sin psi, r - cos psi);
pin equation Phi(theta_b) = pi; D = prod_{+-} (eps^2 + 4 r sin^2((theta +- eta)/2)).
Inputs (the hulls of Lemma 'the member box' for u <= u0 = 1e-3, from tail_box.py):
   X in [4.93052115, 4.97213494], Y in [10.9914185, 11.0363922], nu2 in [0.405283567, 0.40528632].
Method: scaled variables with no division by u (w = theta/u, w' = 1/(sqrt(nu2 t) sqrt(1 - u^2 t/nu2))), u a ball [0, u0].
 zone A  t - 3 = u z, z in [0, ZA]: |sin 2Phi| <= z*Lz (mean value from the pin, |A'| <= 1/eps + 1/2 near the pole);
 zone B  t - 3 in [u ZA, dB]: |sin| <= 1, P_- <= X^2u^2 + r(s^2 W'^2 + Y^2 u^2), closed-form log integral;
 zone C  t in [3 + dB, 4]: |sin| <= 1, ball upper sums on NS pieces.
Usage: python3 sliver_integral.py den ZA dB NS      (the note's run: 1000 5 0.05 4000)
"""
import sys
from flint import arb, ctx

ctx.prec = 200
den = int(sys.argv[1]); ZA = arb(sys.argv[2]); dB = arb(sys.argv[3]); NS = int(sys.argv[4])
u0 = arb(1) / den
U = arb(0).union(u0)                       # u in [0, u0]
X = arb("4.93052115").union(arb("4.97213494"))
Y = arb("10.9914185").union(arb("11.0363922"))
NU = arb("0.405283567").union(arb("0.40528632"))
r = 1 + X * U * U
pi = arb.pi()


def hi(x):
    return arb(x.upper())


def sq(x):                                  # sign-safe square of a ball
    a = x.abs_upper(); b = x.abs_lower()
    return arb(b * b).union(arb(a * a))


def asinc_ball(zmax):                       # asin(z)/z for 0 <= z <= zmax: 1 + sum_k c_k z^2k, c_k <= 1/6
    assert zmax < 0.5
    return arb(1).union(1 + zmax * zmax / (6 * (1 - zmax * zmax)))


def w_of(t):                                # w = theta/u = 2 q asinc(u q), q = sqrt(t/nu2)
    q = (t / NU).sqrt()
    zmax = hi(u0 * q)
    return 2 * q * asinc_ball(zmax)


def wprime(t):                              # dw/dt = 1/(sqrt(nu2 t) sqrt(1 - u^2 t/nu2))
    return 1 / ((NU * t).sqrt() * (1 - U * U * t / NU).sqrt())


def sinth_over_u(t):                        # sin(theta)/u = 2 q sqrt(1 - u^2 q^2)
    q = (t / NU).sqrt()
    return 2 * q * (1 - U * U * q * q).sqrt()


def Pfac(psi_over_u):                       # (eps^2 + 4 r sin^2(psi/2)) / u^2
    psi = U * psi_over_u
    return X * X * U * U + r * sq(psi_over_u) * sq((psi / 2).sinc())


w3 = w_of(arb(3))


def wdiff_over_s(T, s):                     # w(t) - w(3) = 2(q_t - q_3) + 2(q_t d_t - q_3 d_3), d = asinc - 1 in [0, z^2/(6(1-z^2))]
    q3 = (arb(3) / NU).sqrt(); qt = (T / NU).sqrt()
    main = 2 / (NU.sqrt() * (T.sqrt() + arb(3).sqrt()))      # 2 (q_t - q_3)/(t - 3)
    zt = hi(u0 * qt); z3 = hi(u0 * q3)
    et = hi(2 * qt * zt * zt / (6 * (1 - zt * zt))); e3 = hi(2 * q3 * z3 * z3 / (6 * (1 - z3 * z3)))
    err = arb(0).union(et) - arb(0).union(e3)
    return main + err / s

# ---------------- zone C: t in [3 + dB, 4]
a0 = 3 + dB
h = (arb(4) - a0) / NS
C = arb(0)
for i in range(NS):
    ta = a0 + i * h; tb = a0 + (i + 1) * h
    T = ta.union(tb)
    s = T - 3
    Wd = wdiff_over_s(T, s)                 # (w(t) - w(3))/(t - 3), exact quotient + asinc error
    pm_over_s = X * X * U * U / s + r * s * sq(Wd - Y * U / s) * sq((U * (s * Wd - Y * U) / 2).sinc())
    pp = Pfac(w_of(T) + w3 + Y * U)
    f = pm_over_s * pp / (sinth_over_u(T) * (T - 1))
    C += hi(f) * h
C = hi(C)

# ---------------- zone B: s = t - 3 in [u ZA, dB]; requires dB/(u0 ZA) >= e^(1/2) so u^2 ln(dB/(u ZA)) is increasing on (0, u0]
assert (dB / (u0 * ZA)) > arb(1).exp().sqrt()
TB = arb(3).union(3 + dB)
WpB = hi(wprime(TB).abs_upper())
MB = hi(Pfac(w_of(TB) + w3 + Y * U) / (sinth_over_u(TB) * (TB - 1)))
XYhi = hi(X * X + r * Y * Y)
B = MB * (XYhi * u0 * u0 * (dB / (u0 * ZA)).log() + hi(r) * WpB * WpB * dB * dB / 2)
B = hi(B)

# ---------------- zone A: z = (t-3)/u in [0, ZA]
TA = arb(3).union(3 + u0 * ZA)
WpA = hi(wprime(TA))
ppA = Pfac(w_of(TA) + w3 + Y * U)
RA = hi(ppA / (sinth_over_u(TA) * (TA - 1)))
psip = w_of(TA) + w3 + Y * U                 # psi_+/u, bounded away from 0
Aplus = X / (r * sq(psip) * sq((U * psip / 2).sinc())) + arb(1) / 2
Lz = hi(WpA * (U * (1 + U) + 2 / X + 2 * U * U * Aplus))
mx = arb(max(float((ZA * WpA).upper()), float(Y.upper())))
PmA = hi(X * X + r * mx * mx)               # P_-/u^2 <= X^2 + r max(z W', Y)^2 (both terms >= 0)
LzZ = Lz * ZA
assert LzZ > 1
A = hi(u0 * u0 * PmA * RA * (1 + LzZ.log()))

ZIp = hi(A + B + C)
print(f"u0=1/{den} ZA={float(ZA)} dB={float(dB)} NS={NS}")
print(f"zone A <= {float(A.upper()):.6e}   (Lz <= {float(Lz.upper()):.5f}, P-/u^2 <= {float(PmA.upper()):.3f}, R <= {float(RA.upper()):.4f})")
print(f"zone B <= {float(B.upper()):.6e}   (M_B <= {float(MB.upper()):.4f}, W'_B <= {float(WpB):.5f})")
print(f"zone C <= {float(C.upper()):.6f}")
print(f"ZI' = A + B + C <= {float(ZIp.upper()):.6f}   (claimed ZI = 3.1375; holds: {bool(ZIp < arb('3.1375'))})")
