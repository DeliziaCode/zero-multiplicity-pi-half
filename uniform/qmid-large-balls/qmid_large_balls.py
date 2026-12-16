#!/usr/bin/env python3
"""Ball-arithmetic bounds (python-flint arb, 120 bits) for q_j(N), N >= 30000, every 21 <= j0 <= N/2
(Proposition 'q_mid for N >= 30000', Appendix C; companion of the enclosure for 1999 <= N <= 30000).

R(j,N) as in Theorem 'middle rows' (small-j alternative only for j <= M1, weight Omega with 2E(p)); all bounds use (N-1) R <= N R.
  P1  Qa(j) <= Qa(21) for every j >= 21 (points 21..400 in balls; analytic decreasing majorant for j >= 400)
  P2  branch I  (21 <= j <= M1):  q <= Qa(j) + Xbar(y), Xbar decreasing in y = sqrt(N/8) >= sqrt(3750)
  P3  branch II (M1 < j <= N/8):  per M1 = m (61 <= m < 6000) sup at j = m+1 over the N-interval (N as a ball); tail g(6000)
  P4  branch III (N/8 < j <= N/2): per m with N as a ball; tail g3(8 * 6000^2)
Usage: python3 qmid_large_balls.py        (writes output/ball.txt next to this script; also prints it)
Prints: the lines of output/ball.txt, ending with the TOTAL bound for every N >= 30000.
"""
import math, os
from flint import arb, ctx

ctx.prec = 120
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
A = lambda s: arb(s)
TD, CEN, SL = A("1.032350"), A("4.416697"), A("2.245")
PI, GAM = arb.pi(), arb.const_euler()
lines = []


def say(s):
    print(s, flush=True); lines.append(s)


def ub(x):
    return float(x.upper())


def u6(v):  # an upper bound printed with 6 decimals, rounded up (outward)
    return "%.6f" % (math.ceil(float(v) * 1e6) / 1e6)


def E(p):
    return A("4.0386") / (1 - A("3.01232") / (p * p))


def H(n):  # harmonic number H_n, n an arb point
    return (n + 1).digamma() + GAM


def Lceil(c):  # ceil(sqrt(c)/2), exact
    L = math.isqrt(c) // 2
    while 4 * L * L < c:
        L += 1
    while L > 0 and 4 * (L - 1) ** 2 >= c:
        L -= 1
    return L


# ---------------- P1: Qa ----------------
def P(j):
    j = arb(j)
    s = A("2.0048") * (j - 1) + A("6.111")
    s += (A("4.0087") * j * j + A("32.72")) * (j.log() + A("1.2953")) / (4 * j)
    h = H(2 * j)
    s += A("1.0035") * j * h + A("2.036") * h / j
    dg = (A("4.0087") * j * j + 2 * E(j)) * A("6.465") / (2 * (A("0.8105") * j * j - A("1.01")))
    return TD * s + SL + dg + CEN


def Qa(j):
    return P(j) / (2 * arb(j) ** A("1.25"))


qa21 = Qa(21)
say(f"P1  Qa(21) = {qa21.str(10)}")
J0 = 400
worst = max(range(22, J0 + 1), key=lambda j: ub(Qa(j)))
say(f"P1  max_(22<=j<={J0}) Qa(j) <= {u6(ub(Qa(worst)))} (j={worst}); Qa(22) = {Qa(22).str(8)}")
assert all(ub(Qa(j)) < float(qa21.lower()) for j in range(22, J0 + 1))
# tail j >= J0: P(j) <= j(a ln j + b) + K, H_2j <= ln 2j + gamma + 1/(4j)
a = TD * (A("1.002175") + A("1.0035"))
b = TD * (A("2.0048") + A("1.002175") * A("1.2953") + A("1.0035") * (arb(2).log() + GAM))
jj = arb(J0)
K = TD * (-A("2.0048") + A("6.111") + A("8.18") * (jj.log() + A("1.2953")) / jj + A("1.0035") / 4
          + A("2.036") * ((2 * jj).log() + GAM + 1 / (4 * jj)) / jj) + SL + CEN \
    + (A("4.0087") * jj * jj + 2 * E(jj)) * A("6.465") / (2 * (A("0.8105") * jj * jj - A("1.01")))
assert float((4 - b / a).upper()) < math.log(J0)  # (a ln j + b) j^(-1/4) decreasing for j >= J0
tail = (a * jj.log() + b) / (2 * jj ** A("0.25")) + K / (2 * jj ** A("1.25"))
say(f"P1  tail majorant for j >= {J0}: {u6(ub(tail))} (decreasing; a={a.str(6)}, b={b.str(6)}, 4-b/a={(4-b/a).str(5)})")
assert ub(tail) < float(qa21.lower())


# ---------------- P2: Xbar(y) ----------------
def Xbar(y):
    y = arb(y)
    N = 8 * y * y
    Afull = (A("2.0048") * y + A("6.845")) / N + 1 / (4 * (y - 1))
    t1 = PI ** 2 * y ** A("0.75") * Afull / (4 * N)
    t2 = A("4.0832") * PI ** 2 / 40 * y ** A("1.75") * (y.log() + A("1.2953")) / (N * N)
    t3 = A("0.01345") * N / (y - 1) ** A("2.25")
    t4 = A("2.16") * y ** A("0.75") * (1 + N.log()) / (N * N)
    return TD * (t1 + t2 + t3 + t4), [TD * t for t in (t1, t2, t3, t4)]


y0 = A("3750").sqrt()
xb, parts = Xbar(y0)
say(f"P2  Xbar(sqrt 3750) <= {u6(ub(xb))}  (pieces {', '.join('%.2e' % ub(t) for t in parts)}); "
    f"branch I bound Qa(21)+Xbar <= {u6(ub(qa21 + xb))}")
# Xbar at y = m (exact M1 = m case is smaller; this is only the continuous relaxation)
for yy in (100, 1000, 10 ** 4, 10 ** 6):
    say(f"P2  Xbar({yy}) <= {ub(Xbar(yy)[0]):.3e}")


# ---------------- P3/P4 per m ----------------
def NA_full(m, N):
    return A("2.0048") * m + A("6.845") + N / (4 * m)


def G2(m, Nlo, Nhi):
    """sup of q over branch II for M1 = m, N in [Nlo, Nhi]: value at j = m+1 (N a ball) + C2 term."""
    N = arb(Nlo).union(arb(Nhi))
    J = arb(m + 1)
    Llo = Lceil(Nlo - 1)
    assert m + 1 <= Llo and 8 * (m + 1) <= Nlo
    # N/sinc(J pi/N) = J pi / sin(J pi/N) is increasing in N (J pi/N <= pi/2): evaluate at the point Nhi
    NB = (J.log() + A("1.2953")) / (8 * J) * J * PI / (J * PI / Nhi).sin()
    NC1 = A("0.146203") * N * (J.log() - A("0.627")) / J + A("0.215")
    Ndg = N / 4 * A("6.465") / (A("0.8105") * J * J - A("1.01"))
    q = (TD * (NA_full(m, N) + NB + NC1) + SL + Ndg + CEN) / (2 * J ** A("1.25"))
    c2 = TD * A("0.03375") * (1 + arb(Nhi).log()) / arb(Llo) ** A("1.25")
    return q + c2


def G3(m, Nlo, Nhi):
    N = arb(Nlo).union(arb(Nhi))
    Llo = Lceil(Nlo - 1)
    NB = A("1.0262") * ((N / 2).log() + A("1.2953"))      # pi/(8 sin(pi/8)) = 1.02617
    NC1 = A("0.2423") * 8 * ((N / 8).log() - A("0.627"))
    NC2 = A("1.08") * (1 + N.log())
    Ndg = N / 4 * A("6.465") / (A("0.8105") * (N / 8) ** 2 - A("1.01"))
    return (TD * (NA_full(m, N) + NB + NC1 + NC2) + SL + Ndg + CEN) / (2 * arb(Llo) ** A("1.25"))


assert float((PI / (8 * (PI / 8).sin())).upper()) <= 1.0262
MT = 6000
b2 = (0, None); b3 = (0, None)
for m in range(61, MT):
    Nlo, Nhi = max(30000, 8 * m * m), 8 * (m + 1) ** 2 - 1
    v2, v3 = ub(G2(m, Nlo, Nhi)), ub(G3(m, Nlo, Nhi))
    if v2 > b2[0]: b2 = (v2, m)
    if v3 > b3[0]: b3 = (v3, m)
    if m in (61, 62, 63, 64, 70, 100, 200, 1000, 5999):
        say(f"P3/P4 m={m} N in [{Nlo},{Nhi}]: branch II <= {u6(v2)}, branch III <= {u6(v3)}")
say(f"P3  branch II, 61 <= M1 < {MT}: max bound {u6(b2[0])} at M1 = {b2[1]}")
say(f"P4  branch III, 61 <= M1 < {MT}: max bound {u6(b3[0])} at M1 = {b3[1]}")


# tails M1 >= MT (N >= 8 MT^2): closed forms, each piece decreasing (conditions asserted)
def g2(m):
    J = arb(m + 1)
    NA = A("2.0048") * m + A("6.845") + 2 * J * J / m
    NB = (J.log() + A("1.2953")) * PI / (8 * (PI / (8 * J)).sin())
    NC1 = A("1.169624") * J * (J.log() - A("0.627")) + A("0.215")
    Ndg = A("1.61625") * 8 * J * J / (A("0.8105") * J * J - A("1.01"))
    Llo = ((8 * arb(m) ** 2 - 2) / 4).sqrt()
    c2 = TD * A("0.03375") * (1 + (8 * J * J).log()) / Llo ** A("1.25")
    return (TD * (NA + NB + NC1) + SL + Ndg + CEN) / (2 * J ** A("1.25")) + c2


def g3(N):
    N = arb(N); y = (N / 8).sqrt()
    NA = A("2.0048") * y + A("6.845") + N / (4 * (y - 1))
    NB = A("1.0262") * ((N / 2).log() + A("1.2953"))
    NC1 = A("0.2423") * 8 * ((N / 8).log() - A("0.627"))
    NC2 = A("1.08") * (1 + N.log())
    Ndg = N / 4 * A("6.465") / (A("0.8105") * (N / 8) ** 2 - A("1.01"))
    return (TD * (NA + NB + NC1 + NC2) + SL + Ndg + CEN) / (2 * ((N - 1) / 4) ** A("0.625"))


assert math.log(MT + 1) > 4 + 0.627 and math.log(MT + 1) + 1.2953 > 4
t2, t3 = ub(g2(MT)), ub(g3(8 * MT * MT))
say(f"P3  tail M1 >= {MT}: branch II <= g(MT) = {u6(t2)};  P4 tail N >= {8*MT*MT}: branch III <= g3 = {u6(t3)}")
say(f"P3  continuous g(m) at m=61: {u6(ub(g2(61)))};  g3(30000) = {u6(ub(g3(30000)))}")
tot = max(ub(qa21 + xb), b2[0], b3[0], t2, t3)
say(f"TOTAL  q_j(N) <= {u6(tot)} for every N >= 30000 and every 21 <= j0 <= N/2 (ball arithmetic + analytic monotonicity)")
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "ball.txt"), "w").write("\n".join(lines) + "\n")
