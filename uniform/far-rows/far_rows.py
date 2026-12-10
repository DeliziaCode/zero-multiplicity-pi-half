#!/usr/bin/env python3
"""Far row sums (Theorems 'far columns, left rows' and 'far columns, right rows', Computation 'far row sums', Appendix B):
outward-rounded evaluation of the far row sums B_j (left rows j = 1..20) and B^R_m (right rows m = 1..20)
for every u in (0, u0], u0 = 1/den (den = 1000 by default), tau in [0,1].

Every quantity is an arb ball (python-flint, 200 bits); every printed number is a decimal UPPER bound
(arb upper end rounded up at the last printed digit), every lower bound used is an arb lower end.
Inputs: the Krawczyk boxes of the member for u <= u0 (left: setup of left_setup.py; right: the ModelR tail box of
mirror_model.py), taken as arb balls directly (no float conversion).

Group bounds (the proofs are in Appendix B; this script evaluates them):
LEFT row j, K = K_j^hi, a = y_j^hi, kappa = r_hi^2 (1+delta), delta = 1.01e-5, coef = (pi^4/2) K kappa,
   Hhat(t) = coef * t/((t-1)(t-3)(t-a)).
 (1) sum_{k=21}^{400} Hhat(y_k^lo - 1),  y_k^lo = (k-0.01)^2 sinc^2(pi u0 (k-0.01)/2).
 (2) tail: (1/gamma) int_T^inf Hhat <= coef / (gamma T (1-1/T)(1-3/T)(1-a/T)),  T = y_400^lo - 1, gamma = sqrt(2 y_400^lo).
 (3) end:  pi^3 K kappa sqrt(n_hi) * 2 sqrt(1/u0) * T0^{-3/2} / ((1-1/T0)(1-3/T0)(1-a/T0)),  T0 = n_lo/2 - 2,
     n_lo = 1/sin^2(pi u0/2), n_hi = n_lo + 1 (value at u0 bounds every u <= u0: increasing in u).
RIGHT row m, K = K_R^hi, yp = y'_m^hi:
 (P1) sum_{k=2}^{20} int_{k^2}^{k^2+1} pi^3 K kappa t^{3/2}/((t-1)(t-3)) dt / (sqrt(1 - 401/n_lo) (n_lo - yp - 401)),
      integral by upper Riemann sums (integrand decreasing for t > 3).
 (P2) cell [3,4]: u0^2 K d1 d2 (1 + ln(A1/u0)) / (2 sig3 g0), the scaled constants below (see Appendix B).
 (RA) (1/u0) (pi^4/(4*0.7)) K kappa g(t0)/(0.7*4/(pi^2 u0^2) - yp), g(t) = t/((t-1)(t-3)), t0 = y_21^lo' - 1,
      y_21^lo' = w^2 sinc^2(pi u0 w/2) at w = w_20^lo + 1.
 (RB head) mirror index i = 1..400: 4 K kappa (pi^4/16) / ((1-s_i)^3 (1 - 4/(n_lo(1-s_i)))^3) / (tau_i (tau_i - yp)),
      tau_i = x_i^lo - 1, x_i^lo = (w'_20^lo + i)^2 sinc^2(pi u0 (w'_20^lo + i)/2), s_i = (pi u0 (w'_20^hi + i(1 + 1.002 u0))/2)^2.
 (RB tail) i > 400: 4 K kappa (pi^4/16)/(0.3 - 5/n_lo)^3 * [f(T1) + (1/gamma') (1/yp) ln(T1/(T1 - yp))],
      f(t) = 1/(t (t - yp)), T1 = x_401^lo - 1,
      gamma' = min( (4/pi) sqrt(0.21 - 0.4/n_lo - 1/n_lo^2)/u0 ,  pi sqrt(x_401^lo (4/pi^2 - u0^2 x_401^lo)) ).
Usage: python3 far_rows.py [den]      (the note's run: 1000)
Prints the group bounds and the row bounds B_j, B^R_m, one line each.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
from left_setup import setup as setupL
import mirror_model as MR
from mirror_model import ModelR, tail, ConvR
from flint import arb, ctx

ctx.prec = 200
den = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
u0 = arb(1) / den
pi = arb.pi()
t00 = time.time()


def up(x, d=5):
    """decimal string >= the upper end of ball x, d digits after the point"""
    import math
    v = x.upper()
    s = int(math.ceil(float((v * 10 ** d).upper()) * (1 + 1e-15) + 1e-9))
    # exact: s/10^d >= v ?
    while not (arb(s) >= v * 10 ** d):
        s += 1
    return ("%d" % s).rjust(d + 1, "0")[:-d] + "." + ("%d" % s).rjust(d + 1, "0")[-d:]


def upe(x, d=3):
    """scientific upper bound with d digits after the point"""
    import math
    v = x.upper()
    if v <= 0:
        return "0"
    e = int(math.floor(math.log10(float(v))))
    m = v / arb(10) ** e
    s = int(math.ceil(float(m.upper()) * 10 ** d))
    while not (arb(s) >= m * 10 ** d):
        s += 1
    if s >= 10 ** (d + 1):
        s = (s + 9) // 10; e += 1
    return "%d.%se%d" % (s // 10 ** d, ("%d" % (s % 10 ** d)).rjust(d, "0"), e)


def lo(x):
    return arb(x.lower())


def hi(x):
    return arb(x.upper())


def sinc(z):
    return z.sin() / z


delta = arb("1.01e-5")
n_lo = 1 / (pi * u0 / 2).sin() ** 2
n_hi = n_lo + 1
out = []


def say(s):
    print(s, flush=True)
    out.append(s)


# ---------------- LEFT ----------------
M, m, vb, CB, CZ = setupL(20, float(1.0 / den))
Xhi = hi(CB.X.v); Xlo = lo(CB.X.v)
r_hi = 1 + Xhi * u0 * u0
kap = r_hi * r_hi * (1 + delta)
w20 = CB.node(20)["vj"].v
w20lo, w20hi = lo(w20), hi(w20)
say("LEFT box u<=1/%d: X in [%s, %s], w_20 in [%s, %s], e in [%s, %s]  (%.0fs)" % (den, CB.X.v.lower(), CB.X.v.upper(), w20.lower(), w20.upper(), CB.e.v.lower(), CB.e.v.upper(), time.time() - t00))
assert w20lo > arb("19.99")


def ylo(k):
    v = arb(k) - arb("0.01")
    return v * v * sinc(pi * u0 * v / 2) ** 2


# y_k + 1 <= n/2 for k <= 400 and every u <= u0: w_400 <= w20hi + 380(1 + 1.002 u0), s = sin^2(pi u w/2) <= sin^2(pi u0 w/2)
w400 = w20hi + 380 * (1 + arb("1.002") * u0)
ang = pi * u0 * w400 / 2
assert ang < pi / 2
s400 = ang.sin() ** 2
chk = s400 + (pi * u0 / 2) ** 2 < arb("0.5")       # s + 1/n <= 1/2 (1/n <= sin^2(pi u/2))
say("check y_400 + 1 <= n/2: s_400 <= %s, holds: %s" % (up(s400, 6), chk))
assert chk
Y400 = ylo(400); T = Y400 - 1; gam = (2 * Y400).sqrt()
T0 = n_lo / 2 - 2
say("y_21^lo - 1 = %s (lower end %s), y_400^lo >= %s, gamma >= %s, T0 = n_lo/2 - 2 >= %s" % (ylo(21) - 1, (ylo(21) - 1).lower(), Y400.lower(), gam.lower(), T0.lower()))
BL = {}
maxend = arb(0)
for j in range(1, 21):
    nd = CB.node(j)
    if j == 1:
        Kb = (nd["Nj"] * (nd["xj"] - 1) * nd["wt"] / (4 * nd["phi3"] * nd["A3B3"])).v
    else:
        Kb = (nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) / (4 * nd["phi"] * nd["Bmp"])).v
    K = hi(Kb); a = hi(nd["xj"].v)
    coef = pi ** 4 / 2 * K * kap
    S1 = arb(0)
    for k in range(21, 401):
        t = ylo(k) - 1
        assert t > a + 1
        S1 += coef * t / ((t - 1) * (t - 3) * (t - a))
    S2 = coef / (gam * T * (1 - 1 / T) * (1 - 3 / T) * (1 - a / T))
    fac = 1 / ((1 - 1 / T0) * (1 - 3 / T0) * (1 - a / T0))
    S3 = pi ** 3 * K * kap * n_hi.sqrt() * 2 * (1 / u0).sqrt() * T0 ** (arb(-3) / 2) * fac
    # the constant of Corollary amp (ii) on t >= n/2 - 2: sup f(t) (n/2-1)^{3/2} <= ((n/2-1)/T0)^{3/2} fac
    endc = ((n_lo / 2 - 1) / T0) ** (arb(3) / 2) * fac
    maxend = max(maxend, hi(endc)) if j > 1 else hi(endc)
    tot = S1 + S2 + S3
    BL[j] = tot
    say("L j=%2d K<=%s y_j<=%s  cells21..400 %s  tail %s  end %s  B_j <= %s" % (j, up(K, 6), up(a, 4), up(S1), upe(S2), up(S3), up(tot)))
say("end-region constant sup_{t>=n/2-2} f(t)(n/2-1)^{3/2} <= %s (max over j; y_j<=401)" % up(maxend, 6))
say("max_j B_j <= %s  (%.0fs)" % (up(max((hi(v) for v in BL.values()))), time.time() - t00))

# ---------------- RIGHT ----------------
MRm = ModelR(20); mR = MRm.m
ok, vbR, info = tail(MRm, float(1.0 / den), verbose=False)
assert ok
V0, uint, tau = info["V0"], info["uint"], info["tau"]
Vb = [MRm.var(i, V0[i] + uint * vbR[i]) for i in range(mR)]
uu = MRm.var(mR, uint)
CR = ConvR(MRm, Vb, uu, tau)
XhiR = hi(CR.X.v)
r_hiR = 1 + XhiR * u0 * u0
kapR = r_hiR * r_hiR * (1 + delta)
wp20 = CR.node(20)["th"].v
wp20lo, wp20hi = lo(wp20), hi(wp20)
say("RIGHT box: X <= %s, w'_20 in [%s, %s]  (%.0fs)" % (XhiR, wp20.lower(), wp20.upper(), time.time() - t00))
assert wp20lo > arb("19.99")


def xplo(i):
    v = wp20lo + i
    return v * v * sinc(pi * u0 * v / 2) ** 2


def sphi(i):
    v = wp20hi + i * (1 + arb("1.002") * u0)
    return (pi * u0 * v / 2) ** 2


assert sphi(400) < arb("0.7")
assert pi * u0 * (wp20lo + 401) / 2 < pi / 2
# --- P2 scaled constants (sliver [3,4]); e, X from the left box (the member's eta = e pi u, eps = X u^2)
e_lo, e_hi = lo(CB.e.v), hi(CB.e.v)
z0 = pi * u0                                    # 2 sin(pi u/2) <= pi u
A0 = z0.asin() / z0                             # asin(z)/z increasing: phi_4 = 2 asin(2/sqrt n) <= 2 asin(pi u) <= 2 pi u A0
bq = 3 ** arb("0.5") * sinc(pi * u0 / 2) / (1 + (pi * u0 / 2) ** 2).sqrt()   # phi_3 >= pi u bq
Q = pi * max(hi(2 * A0 - e_lo), hi(e_hi - bq))  # |phi - eta| <= u Q on [phi_3, phi_4]
d1 = XhiR * XhiR * u0 * u0 + r_hiR * Q * Q
d2 = XhiR * XhiR * u0 * u0 + r_hiR * (pi * (2 * A0 + e_hi)) ** 2
sig3 = pi * bq * sinc(2 * pi * u0 * A0)         # sin(phi_3) >= u sig3
D2lo = (pi * (bq + e_lo)) ** 2 * sinc(pi * u0 * (2 * A0 + e_hi) / 2) ** 2   # eps^2 + 4 r sin^2((phi+eta)/2) >= u^2 D2lo
XloR = min(Xlo, lo(CR.X.v))
lam0 = u0 / 2 + (1 + XhiR * u0 * u0 / 2) * (1 / XloR + u0 * u0 * XhiR / D2lo)  # Lambda <= lam0/u^2
A1 = pi * pi * lam0 / sig3                      # a <= A1/u
assert A1 / u0 > 1
say("P2 constants: A0=%s bq>=%s Q<=%s d1<=%s d2<=%s sig3>=%s D2lo>=%s lam0<=%s A1<=%s" % (up(A0, 6), lo(bq), up(Q, 4), up(d1, 4), up(d2, 4), lo(sig3), lo(D2lo), up(lam0, 6), up(A1, 4)))
# --- gamma' (RB tail)
X401 = xplo(401)
gA = 4 / pi * (arb("0.21") - arb("0.4") / n_lo - 1 / n_lo ** 2).sqrt() / u0
gB = pi * (X401 * (4 / pi ** 2 - u0 * u0 * X401)).sqrt()
gamp = min(lo(gA), lo(gB))
say("RB tail: x'_401^lo >= %s, gamma'_A >= %s, gamma'_B >= %s, gamma' >= %s" % (X401.lower(), gA.lower(), gB.lower(), gamp.lower()))
t0RA = (wp20lo * 0 + w20lo + 1)            # w_21 >= w_20 + 1 (left node law)
yRA = t0RA * t0RA * sinc(pi * u0 * t0RA / 2) ** 2 - 1
gRA = yRA / ((yRA - 1) * (yRA - 3))
nlo4 = 4 / (pi * pi * u0 * u0)
h = arb(1) / 1000
BR = {}
for mm in range(1, 21):
    nd = CR.node(mm)
    yp = hi(nd["vj"].v)
    Kexpr = nd["Nj"] * (CR.nu - CR.u * CR.u * (nd["vj"] + 1)) * (CR.nu - CR.u * CR.u * (nd["vj"] + 3)) / (4 * nd["phiR"] * CR.r * CR.r * CR.r * CR.r * nd["Pm"])
    K = hi(Kexpr.v)
    # P1
    I = arb(0)
    for k in range(2, 21):
        for s in range(1000):
            t = arb(k * k) + h * s
            I += h * t ** (arb(3) / 2) / ((t - 1) * (t - 3))
    P1 = pi ** 3 * K * kapR * I / ((1 - 401 / n_lo).sqrt() * (n_lo - yp - 401))
    # P2
    g0 = 4 / pi ** 2 - u0 * u0 * (yp + 4)
    P2 = u0 * u0 * K * d1 * d2 * (1 + (A1 / u0).log()) / (2 * sig3 * g0)
    # RA
    RA = (1 / u0) * pi ** 4 / (4 * arb("0.7")) * K * kapR * gRA / (arb("0.7") * nlo4 - yp)
    # RB head
    head = arb(0)
    for i in range(1, 401):
        tau_ = xplo(i) - 1
        assert tau_ > yp
        si = sphi(i)
        head += 4 * K * kapR * (pi ** 4 / 16) / ((1 - si) ** 3 * (1 - 4 / (n_lo * (1 - si))) ** 3) / (tau_ * (tau_ - yp))
    # RB tail
    T1 = X401 - 1
    Ct = 4 * K * kapR * (pi ** 4 / 16) / (arb("0.3") - 5 / n_lo) ** 3
    tl = Ct * (1 / (T1 * (T1 - yp)) + (1 / gamp) * (T1 / (T1 - yp)).log() / yp)
    tot = P1 + P2 + RA + head + tl
    BR[mm] = tot
    say("R m=%2d K_R<=%s y'_m<=%s  P1 %s  P2 %s  RA %s  RBhead %s  RBtail %s  B^R_m <= %s" % (mm, up(K, 6), up(yp, 4), upe(P1), upe(P2), upe(RA), up(head), upe(tl), up(tot)))
say("max_m B^R_m <= %s  (%.0fs)" % (up(max((hi(v) for v in BR.values()))), time.time() - t00))
say("done")
