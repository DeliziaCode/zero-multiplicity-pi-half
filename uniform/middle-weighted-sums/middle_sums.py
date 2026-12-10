"""Closed-form majorant for the zone-weighted middle row sum S(j,N) (Lemma 'zone-weighted middle sums', Computation 'zone-weighted
sums', Appendix B), in ball arithmetic (python-flint, 128 bits).

Setting: N >= 1999, j <= N/2 (S(N-j,N) = S(j,N)), th = pi/(2N), x = j th, L = ceil(sqrt(N-1)/2) >= 23,
omega_k = (min(k,L)/min(j,L))^(5/4) >= v_k/v_j, K0(j,k) = j^2/(2k^2|k^2-j^2|),
F_jk = K0(j,k) R_jk exactly, R = sinc^2(2x)/(sinc^2(2y) sinc(x+y) sinc(|x-y|)), y = k th.
Pieces: S1 (k<j), S2 (j<k<=N/2), S3a (k=N-k', k'<=N/4), S3b (N/4<k'<N/2).
Regime I 21<=j<=L, II L<j<=N/8 (0<x<=pi/16), III N/8<j<=N/2 (pi/16<x<=pi/4).
Every regime bound is nonincreasing in N at fixed x (j = 2xN/pi), so it is evaluated at N = 1999 (P(L) <= P(23)).
Prints every constant as a ball; asserts every stated inequality.

Usage: python3 middle_sums.py      (prints every constant as a ball and asserts each stated inequality)
"""
from flint import arb, ctx

ctx.prec = 128
pi = arb.pi(); gam = arb.const_euler(); ln2 = arb.const_log2()
c0 = ln2 + gam                      # H_{2j} <= ln j + c0 + 1/(4j)
one = arb(1)


def sinc(z):
    return arb(z).sinc()


def H_up(n):                        # H_n <= ln n + gamma + 1/(2n)  (n >= 1)
    n = arb(n)
    return n.log() + gam + 1 / (2 * n)


def le(a, b, what):
    ok = arb(a) < arb(b)
    print(("OK  " if ok else "FAIL"), what, ":", arb(a).str(12, radius=False), "<", arb(b).str(12, radius=False))
    assert ok, what


print("== lemma constants ==")
s8 = sinc(pi / 8)
print("sinc(pi/8) =", s8.str(15))
le(0.97449, s8, "sinc(pi/8) > 0.97449"); le(s8, 0.9745, "sinc(pi/8) < 0.9745 (so 0.9745 is NOT a lower bound)")
kap = lambda y: 1 / (sinc(pi * y / 2) ** 2 * sinc(pi * y))
k14, k12 = kap(arb(1) / 4), kap(arb(1) / 2)
print("kappa(1/4) =", k14.str(10), " kappa(1/2) =", k12.str(10))
le(k14, 1.1697, "kappa(1/4) <= 1.1697"); le(k12, 1.938, "kappa(1/2) <= 1.938")
le((k14 - 1) / (arb(1) / 4) ** 2, 2.8, "(kappa(y)-1)/y^2 at y=1/4 <= 2.8")
c2 = (1 / sinc(pi / 4) ** 2 - 1) / (pi / 4) ** 2
le(c2, 0.379, "c2 = (1/sinc^2(pi/4)-1)/(pi/4)^2 <= 0.379 ; 1/sinc^2 x <= 1+c2 x^2 on (0,pi/4]")
le(1 + arb('0.379') * (pi / 4) ** 2, 1.234, "1+0.379(pi/4)^2 <= 1.234")
c3s = ((pi / 2) ** 3 - 1) / (pi / 2) ** 2
le(c3s, 1.1656, "c3s: 1/sinc^3 z <= 1 + c3s z^2 on (0,pi/2]")
c4 = 1 / (2 * (1 - pi ** 2 / 32))   # 1/(1-p^2/2) <= 1 + c4 p^2 on [0,pi/4]
cS3 = c2 + c4 + c2 * c4 * (pi / 4) ** 2
print("c2 =", c2.str(8), " c3s =", c3s.str(8), " c4 =", c4.str(8), " cS3 =", cS3.str(8), " c0 = ln2+gamma =", c0.str(10))
le(2 / pi, arb(2) / pi + 1e-30, "2/pi value " + (2 / pi).str(10))
# h_j = H_{j-1}+H_{2j-1}-H_j = H_{2j} - 3/(2j) <= ln j + c0 - 5/(4j); check vs 1.2840 and exact values
for j in (21, 22, 30, 100, 1000):
    hj = sum((arb(1) / k for k in range(1, 2 * j + 1)), arb(0)) - arb(3) / (2 * j)
    print("  j=%d  h_j - ln j = %s   (bound c0 - 5/(4j) = %s)" % (j, (hj - arb(j).log()).str(10), (c0 - arb(5) / (4 * j)).str(10)))
    le(hj - arb(j).log(), c0, "h_j - ln j < c0 = 1.27036 < 1.2840, j=%d" % j)
# H_n <= ln n + gamma + 1/(2n) spot check (standard inequality, e.g. Young 1991)
Hn = arb(0)
for n in range(1, 5001):
    Hn += arb(1) / n
    if n in (1, 2, 10, 41, 1000, 5000):
        le(Hn, H_up(n), "H_%d <= ln n + gamma + 1/(2n)" % n)

print("== M(j) = sum_k (k/j)^(5/4) K0(j,k) = (j^(3/4)/2) sum_{k!=j} k^(-3/4)/|k^2-j^2|  (N -> inf limit, regime I) ==")
K = 20000
kp = [arb(k) ** arb('-0.75') for k in range(K + 1)]
Ms = {}
for j in range(21, 61):
    s = arb(0)
    for k in range(1, K + 1):
        if k != j:
            s += kp[k] / abs(k * k - j * j)
    tail = (arb(4) / 7) * arb(K) ** arb('-1.75') / (1 - arb(j * j) / K ** 2)
    Ms[j] = arb(j) ** arb('0.75') / 2 * (s + tail.union(arb(0)))
Mc = lambda j: (2 + (arb(j).log() + c0) / 2) / j
for j in (21, 22, 23, 25, 30, 40, 60):
    print("  M(%d) = %s" % (j, Ms[j].str(10)))
Mmax = Ms[21]
for j in range(22, 61):
    le(Ms[j], Mmax, "M(%d) < M(21)" % j) if j in (22, 60) else None
    assert Ms[j] < Mmax
le(Mc(61), Mmax, "crude bound M(j) <= (2+(ln j+c0)/2)/j at j=61 (decreasing) < M(21)")
Mmax = Mmax.upper() if hasattr(Mmax, 'upper') else Mmax
print("  sup_{j>=21} M(j) = M(21) <=", arb(Mmax).str(10))

print("== P(23) = sum_k min(1,k/23)^(5/4)/k^2 ==")
L = 23
P23 = sum((arb(k) ** arb('-0.75') for k in range(1, L + 1)), arb(0)) / arb(L) ** arb('1.25')
P23 += arb(2).zeta() - sum((arb(1) / k ** 2 for k in range(1, L + 1)), arb(0))
print("  P(23) =", P23.str(10))

N = arb(1999)
print("== regime I (21 <= j <= L), N >= 1999 ==")
Lc = (arb(1998).sqrt()) / 2 + 1     # L <= sqrt(N-1)/2 + 1; L/N decreasing
rho1I = 1 / sinc(pi * Lc / N)
E2I = c3s * pi ** 2 * Lc ** arb('1.25') * arb(21) ** arb('-0.25') * H_up(2 * Lc) / (4 * N ** 2)
S3aI = pi ** 2 / (8 * N ** 2) * (5 * Lc + cS3 * pi ** 2 * Lc ** 2 / (4 * N))
S3bI = pi ** 4 * Lc ** 2 * H_up(N / 2) / (2 * N ** 3)
UI = rho1I * arb(Mmax) + E2I + S3aI + S3bI
print("  rho1 =", rho1I.str(10), " E2 =", E2I.str(5), " S3a =", S3aI.str(5), " S3b =", S3bI.str(5))
print("  U_I(mine) =", UI.str(10))


def ubar(j):
    j = arb(j); return (j.log() + c0 - 2) / (2 * j)


def vbar(j):
    j = arb(j); return (j.log() + c0 - 2) / (2 * j) + arb(9) / (8 * j * j)


HN = H_up(N); HN2 = H_up(arb(999))


def phiII(a, b):
    jlo = max(arb(24), 2 * a * N / pi) if a > 0 else arb(24)
    rho1 = 1 / sinc(2 * b)
    main = rho1 / 2 * (P23 + ubar(jlo)) + vbar(jlo) / 2
    E2 = c3s * pi * b * HN / (2 * N)
    S3a = (1 - (2 * b).cos()) / 4 * (P23 + cS3 * pi ** 2 / (4 * N))
    S3b = (2 * b).sin() ** 2 * pi ** 2 * HN2 / (2 * N)
    return main + E2 + S3a + S3b, (main, E2, S3a, S3b)


def phiIII(a, b):
    jlo = 2 * a * N / pi
    c3 = a.cos() ** 2 * sinc(a) / sinc(3 * b / 2)
    S1a = c3 / 2 * (P23 + c2 * pi ** 2 / (4 * N) + 2 / (3 * jlo) * (1 + c2 * pi ** 2 / 16))
    S1b = 1 / sinc(2 * b) / 2 * (2 / jlo + (jlo.log() + c0) / (2 * jlo))
    z = 4 * b if 4 * b < pi / 2 else pi / 2
    S2 = sinc(2 * a) ** 2 / sinc(z) ** 3 * vbar(jlo) / 2 + sinc(2 * a) ** 2 * (pi / 2) ** 3 / (36 * jlo)
    S3a = (1 - (2 * b).cos()) / 4 * (P23 + cS3 * pi ** 2 / (4 * N))
    S3b = (2 * b).sin() ** 2 * pi ** 2 * HN2 / (2 * N)
    return S1a + S1b + S2 + S3a + S3b, (S1a, S1b, S2, S3a, S3b)


print("== regime II (L < j <= N/8): sup over x in (0, pi/16], partition ==")
x1 = 24 * pi / (2 * N)
pts = [arb(0), x1]
m = 3000
for i in range(1, m + 1):
    pts.append(x1 + (pi / 16 - x1) * i / m)
best = None
for a, b in zip(pts[:-1], pts[1:]):
    v, parts = phiII(a, b)
    if best is None or v.upper() > best[0].upper():
        best = (v, a, b, parts)
UII = best[0]
print("  U_II(mine) =", UII.str(10), " at x in [%s, %s], j_lo = %s" % (best[1].str(5), best[2].str(5), (max(arb(24), 2 * best[1] * N / pi)).str(5)))
print("  parts (main, E2, S3a, S3b):", [p.str(5) for p in best[3]])
v_end, parts_end = phiII(pi / 16 - (pi / 16 - x1) / m, pi / 16)
print("  value on the last cell (x near pi/16):", v_end.str(6), [p.str(4) for p in parts_end])

print("== regime III (N/8 < j <= N/2): sup over x in [pi/16, pi/4], partition ==")
m = 3000
pts = [pi / 16 + (pi / 4 - pi / 16) * i / m for i in range(m + 1)]
best = None
for a, b in zip(pts[:-1], pts[1:]):
    v, parts = phiIII(a, b)
    if best is None or v.upper() > best[0].upper():
        best = (v, a, b, parts)
UIII = best[0]
print("  U_III(mine) =", UIII.str(10), " at x in [%s, %s]" % (best[1].str(5), best[2].str(5)))
print("  parts (S1a, S1b, S2, S3a, S3b):", [p.str(5) for p in best[3]])

U = max(UI.upper(), UII.upper(), UIII.upper())
Lam = arb('1.0613') * (1 + 2 * arb('0.15'))
print("== result ==")
print("  U(mine) = max(U_I, U_II, U_III) <=", arb(U).str(8), "   Lambda =", Lam.str(8), "  Lambda*U <=", (Lam * U).str(8))
le(U, arb('0.16519'), "U(mine) <= claimed U = 0.16519")
le(Lam * U, arb('0.22791'), "Lambda*U(mine) <= 0.22791")
