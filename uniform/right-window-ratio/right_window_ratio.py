#!/usr/bin/env python3
"""Right-row window ratios (Lemma 'far window factor', Computation 'envelope ratios', Appendix B; right rows): three-cell window
factor of the right rows' far columns, in ball arithmetic (python-flint, 128 bits).
Cell bound of the head part: A <= 4 K r^2 (1+d) n / (u^4 t_lo (t_lo-1)(t_lo-3) tau (tau - x'_m)), tau = x'_p - 1, t_lo = n - x'_p - 1 (sup over
t in [x_p - 1, x_p + 1]). Window entry <= (1+2b) sup_J G sup_{I_k u J} Phi_t with J one of I_k-1, I_k, I_k+1, all inside
[x_p - 2, x_p + 2]  ->  tau -> tau - 1, t_lo -> t_lo - 1. Ratio window/cell bound = [tau (tau - x'_m)] / [(tau-1)(tau-1-x'_m)] * T,
T = t-part ratio, bounded explicitly.
Inputs: x'_p >= v^2 sinc^2(pi u0 v / 2), v = 19.99 + (p - 20) (mirror node bound); x'_m <= lam_bar m^2 + 3.2/N (Lemma 'node shift'(b)),
lam_bar = nu2_hi pi^2/4 ((N+1)/N)^2 at N >= 1999, nu2_hi = 0.405286074.
Usage: python3 right_window_ratio.py      (u0 = 1/2000)
Prints (every bound as an upper end rounded up) lam_bar, the ratio RB (max over m <= 20, p >= 21), the threshold of x'_20, the ratio RA, and the weighted factor for m = 20.
"""
import math
from fractions import Fraction
from flint import arb, ctx
ctx.prec = 128
def up(x, d):
    """Decimal string of an upper bound of the ball x, rounded up at d decimals (exact: the upper end as a fraction)."""
    m, e = x.upper().mid().man_exp()
    q = Fraction(int(m)) * (Fraction(2) ** int(e))
    k = math.ceil(q * 10 ** d)
    return "%.*f" % (d, Fraction(k, 10 ** d))
pi = arb.pi()
u0 = arb(1) / 2000; Nmin = 1999
nu_hi = arb("0.405286074")
lam = nu_hi * pi ** 2 / 4 * ((arb(Nmin) + 1) / Nmin) ** 2
def xp_lo(p):
    v = arb("19.99") + (p - 20); q = pi * u0 * v / 2
    return v * v * (q.sin() / q) ** 2
def xm_hi(m): return lam * m * m + arb("3.2") / Nmin
n_lo = 4 / (pi * pi) / (u0 * u0)
X = arb("0.3") * n_lo            # t_lo >= n (1 - s'_hi) - 1 >= 0.3 n - 1 in RB (s'_hi < 0.7)
T = ((X - 4) / (X - 5)) ** 3 * (X - 1) / (X - 2)   # generous bound of the t-part ratio [t(t-1)(t-3)]/[(t-1)(t-2)(t-4)], t = t_lo >= X - 1
print("lam_bar = %s ; x'_20 <= %s ; x'_21 >= %s ; t-part ratio <= %s" % (lam.str(10), xm_hi(20).str(10), xp_lo(21).str(10), T.str(8)))
best = None
for m in range(1, 21):
    for p in range(21, 60):
        tau = xp_lo(p) - 1; xm = xm_hi(m)
        r = tau * (tau - xm) / ((tau - 1) * (tau - 1 - xm)) * T
        if best is None or r.upper() > best[0].upper(): best = (r, m, p)
r, m, p = best
print("RB: max ratio window/table over m <= 20, p >= 21 (decreasing in p, increasing in x'_m): %s at (m, p) = (%d, %d) ; upper bound %s" % (r.str(10), m, p, up(r, 7)))
for xx in ("400.4023", "400.4033", "400.45", "400.5", "400.6747"):
    tau = xp_lo(21) - 1; xm = arb(xx)
    rr = tau * (tau - xm) / ((tau - 1) * (tau - 1 - xm)) * T
    print("   ratio at x'_20 = %s : <= %s" % (xx, up(rr, 7)))
# x'_20 threshold where the ratio reaches 1.0287
lo, hi = 400.0, 401.0
for _ in range(60):
    mid = (lo + hi) / 2; tau = xp_lo(21) - 1; xm = arb(mid)
    rr = tau * (tau - xm) / ((tau - 1) * (tau - 1 - xm)) * T
    if rr.upper() > 1.0287: hi = mid
    else: lo = mid
print("   the factor 1.0287 covers RB for every x'_20 <= %.4f" % lo)
# RA cells: A <= C g(x_k^lo - 1) n/(n-t) / (y_j - t), g(t) = t/((t-1)(t-3)), with n/(n-t) <= 1/0.7 and y_j - t >= 0.7 n - x'_m on cells
# with t <= 0.3 n; window: g(x^lo - 2)/g(x^lo - 1), and a neighbour cell reaching t <= 0.3 n + 1 changes both (n - t)-type factors:
# n/(n-t) by at most 1 + 1/(0.7 n - 1) and 1/(y_j - t) by at most 1 + 1/(0.7 n - 1 - x'_m), x'_m <= x'_20.
def g(t): return t / ((t - 1) * (t - 3))
def xl(k):
    v = arb(k) - arb("0.01"); q = pi * u0 * v / 2
    return v * v * (q.sin() / q) ** 2
ra = max((g(xl(k) - 2) / g(xl(k) - 1)) for k in range(21, 40))
print("RA: max g(x^lo-2)/g(x^lo-1) <= %s (k=21); a neighbour cell reaching past 0.3 n (t <= 0.3 n + 1): n/(n-t) <= 1/(0.7 - 1/n), factor 1 + 1/(0.7 n - 1) <= 1 + %s (n >= %s)" % (up(ra, 7), up(1 / (arb("0.7") * n_lo - 1), 9), n_lo.str(10)))
f1 = 1 + 1 / (arb("0.7") * n_lo - 1); f2 = 1 + 1 / (arb("0.7") * n_lo - 1 - xm_hi(20))
print("   and the factor 1/(y_j - t) of the cell bound changes by at most 1 + 1/(0.7 n - 1 - x'_20) <= 1 + %s" % up(f2 - 1, 9))
print("RA with both factors: <= %s" % up(ra * f1 * f2, 7))
print("P1 (left cols 2..20), P2 (sliver [3,4]): |sin| <= 1 cell integrals; the windows of columns 1..20 stay in their cells (wall / left no-crossing), so the window entry <= the cell integral: factor 1.")
# weighted (effective) factor of the RB head for m = 20: sum ratio_p g_p / sum g_p, g_p = (4.0087 p^2 + 2E(p))/(tau (tau - x'))
E2 = lambda p: arb("4.0386") / (1 - arb("3.01232") / (p * p))
num = arb(0); dnm = arb(0)
for p in range(21, 201):
    tau = xp_lo(p) - 1; xm = xm_hi(20)
    gp = (arb("4.0087") * p * p + 2 * E2(p)) / (tau * (tau - xm))
    num += gp * tau * (tau - xm) / ((tau - 1) * (tau - 1 - xm)) * T; dnm += gp
print("RB head m = 20: weighted window factor over p = 21..200 <= %s (max 1.0286 only on p = 21)" % up(num / dnm, 5))
