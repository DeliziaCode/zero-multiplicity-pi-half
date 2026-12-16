#!/usr/bin/env python3
"""Enclosure of q_mid(N, j0) for every integer N in [Nlo, Nhi] (default 1999..30000) and every j0 in [21, N//2]
(Computation 'q_mid for 1999 <= N <= 30000', Appendix C; Theorem 'middle rows').

q_j(N) = (c R(j,N) + CEN) / (2 min(L, j)^{5/4}),  c = N-1, L = least integer with 4 L^2 >= c, CEN = 4.416697,
R(j,N) = TD*Fs + 2.245/N + diag  (rows j > N/2 use j0 = N - j).  H(2j) is the exact harmonic number for 2j <= 50 and the
upper bound G + ln m + 1/(2m) for m > 50.  The diagonal term uses the weight max(8.13, 2E(j)), which can only raise R.

Arithmetic.  (A) Directed-rounding float64 interval arithmetic on numpy arrays (every + - * / sqrt outward by one ulp via
np.nextafter; log and sin outward by 8 ulp; decimal constants outward by one ulp; all quantities positive, asserted).  Every pair
(N, j0) gets a rigorous [q_lo, q_hi].  The one assumption beyond IEEE-754 is that libm log/sin are within 8 ulp, tested in (B).
(B) The same formula in python-flint arb (128 bits) at 30000 pseudo-random pairs and at every pair with q_hi >= QTOP; the script
checks that the numpy interval contains the arb ball (to a relative 1e-12) and reports the largest arb upper bound.
Usage: python3 qmid_enclosure.py [Nlo Nhi [QTOP]]     (the note's run: 1999 30000 2.85; about 10 minutes)
Prints: number of pairs, max q_hi and its position, the pairs with q_hi >= QTOP, the arb comparison.
"""
import sys, math, time, random
from fractions import Fraction
import numpy as np
from flint import arb, ctx

INF = np.inf
up = lambda x: np.nextafter(x, INF)
dn = lambda x: np.nextafter(x, -INF)


def up_n(x, n):
    for _ in range(n):
        x = np.nextafter(x, INF)
    return x


def dn_n(x, n):
    for _ in range(n):
        x = np.nextafter(x, -INF)
    return x


def C(s):
    """decimal constant as an interval (float64 pair)"""
    f = float(Fraction(s))
    return (dn(np.float64(f)), up(np.float64(f)))


def iv(x):
    x = np.asarray(x, dtype=np.float64)
    return (x, x)


def chk(a):
    assert np.all(a[0] > 0), "positivity assumption violated"
    return a


def add(a, b):
    return (dn(a[0] + b[0]), up(a[1] + b[1]))


def mul(a, b):
    chk(a), chk(b)
    return (dn(a[0] * b[0]), up(a[1] * b[1]))


def div(a, b):
    chk(a), chk(b)
    return (dn(a[0] / b[1]), up(a[1] / b[0]))


def imin(a, b):
    return (np.minimum(a[0], b[0]), np.minimum(a[1], b[1]))


def ilog(a):
    chk(a)
    return (dn_n(np.log(a[0]), 8), up_n(np.log(a[1]), 8))


def isin(a):          # a within [0, pi/2 + tiny]; sin increasing there
    chk(a)
    lo = dn_n(np.sin(a[0]), 8)
    hi = np.minimum(up_n(np.sin(a[1]), 8), 1.0)
    return (lo, hi)


def sub_pos(a, b):    # a - b, caller guarantees the true difference > 0
    r = (dn(a[0] - b[1]), up(a[1] - b[0]))
    assert np.all(r[0] > 0)
    return r


def isqrt4(a):        # a^(1/4) via two correctly rounded square roots
    chk(a)
    return (dn(np.sqrt(dn(np.sqrt(a[0])))), up(np.sqrt(up(np.sqrt(a[1])))))


PI = (dn(np.float64(math.pi)), up(np.float64(math.pi)))
GAM = (dn(np.float64(0.5772156649015329)), up(np.float64(0.5772156649015329)))   # |error| < 1e-16 < 1 ulp
TD = C("1.032350")
CEN = C("4.416697")
K = {s: C(s) for s in ("2.0048", "6.845", "6.111", "4.0087", "32.72", "1.2953", "1.0035", "2.036", "0.0269", "0.146203", "0.627", "0.215",
                       "0.2423", "4.32", "2.245", "0.5", "6.465", "0.8105", "1.01", "4.0386", "3.01232", "8.13", "1.25")}
HEXACT = [Fraction(0)]
for _i in range(1, 51):
    HEXACT.append(HEXACT[-1] + Fraction(1, _i))


def harm(m):
    """interval for the quantity H(m) of parts(): exact H_m for m <= 50, G + ln m + 1/(2m) for m > 50 (m integer array)"""
    out_lo = np.empty(m.shape)
    out_hi = np.empty(m.shape)
    small = m <= 50
    if small.any():
        tab_lo = np.array([float(h) for h in HEXACT])
        tab_hi = np.array([float(h) for h in HEXACT])
        # float(Fraction) is correctly rounded; widen by one ulp
        mi = m[small].astype(int)
        out_lo[small] = dn(tab_lo[mi])
        out_hi[small] = up(tab_hi[mi])
    big = ~small
    if big.any():
        mb = iv(m[big])
        t = add(add(GAM, ilog(mb)), div(iv(np.ones(mb[0].shape)), mul(iv(np.full(mb[0].shape, 2.0)), mb)))
        out_lo[big], out_hi[big] = t
    return (out_lo, out_hi)


def isqrtfloor(n):
    return math.isqrt(n)


def Lof(c):
    L = math.isqrt(c) // 2
    while 4 * L * L < c:
        L += 1
    while L > 0 and 4 * (L - 1) ** 2 >= c:
        L -= 1
    return L


def q_interval(N, j):
    """rigorous [q_lo, q_hi] arrays for j (float64 array of integers, 21 <= j <= N//2) at integer N"""
    j = np.asarray(j, dtype=np.float64)
    one = lambda: iv(np.ones(j.shape))
    Nf = iv(np.full(j.shape, float(N)))
    jj = iv(j)
    M1 = math.isqrt(N // 8)
    M1f = iv(np.full(j.shape, float(M1)))
    k = lambda s: (np.full(j.shape, K[s][0]), np.full(j.shape, K[s][1]))
    # Afull = (2.0048 M1 + 6.845)/N + 1/(4 M1)
    Afull = add(div(add(mul(k("2.0048"), M1f), k("6.845")), Nf), div(one(), mul(iv(np.full(j.shape, 4.0)), M1f)))
    # Asm = (2.0048 (j-1) + 6.111)/N + 2 sin^2(j pi/(2N)) Afull   (only used for j <= M1)
    jm1 = iv(j - 1)
    x2 = div(mul(jj, (np.full(j.shape, PI[0]), np.full(j.shape, PI[1]))), mul(iv(np.full(j.shape, 2.0)), Nf))
    s2 = isin(x2)
    Asm = add(div(add(mul(k("2.0048"), jm1), k("6.111")), Nf), mul(mul(iv(np.full(j.shape, 2.0)), mul(s2, s2)), Afull))
    useSm = j <= M1
    A = (np.where(useSm, np.minimum(Afull[0], Asm[0]), Afull[0]), np.where(useSm, np.minimum(Afull[1], Asm[1]), Afull[1]))
    # B = min(0.5, (4.0087 j^2 + 32.72)/N) (ln j + 1.2953) / (4 j sinc(j pi/N))
    j2 = mul(jj, jj)
    capB = imin(k("0.5"), div(add(mul(k("4.0087"), j2), k("32.72")), Nf))
    lnj = ilog(jj)
    x1 = div(mul(jj, (np.full(j.shape, PI[0]), np.full(j.shape, PI[1]))), Nf)
    s1 = isin(x1)
    sinc = (dn(s1[0] / x1[1]), up(s1[1] / x1[0]))
    Bv = div(mul(capB, add(lnj, k("1.2953"))), mul(mul(iv(np.full(j.shape, 4.0)), jj), sinc))
    # C1
    H2 = harm(2 * j)
    c1a = add(div(add(mul(mul(k("1.0035"), jj), H2), div(mul(k("2.036"), H2), jj)), Nf),
              div(mul(k("0.0269"), j2), iv(np.full(j.shape, float(M1) ** 3))))
    lj627 = sub_pos(lnj, k("0.627"))
    c1b = add(div(mul(k("0.146203"), lj627), jj), div(k("0.215"), Nf))
    c1c = div(mul(k("0.2423"), lj627), jj)
    selA = j <= M1
    selB = (~selA) & (j <= N / 8)
    C1 = (np.where(selA, c1a[0], np.where(selB, c1b[0], c1c[0])), np.where(selA, c1a[1], np.where(selB, c1b[1], c1c[1])))
    # C2 = 4.32 j^2 (1 + ln N)/N^3
    lnN = ilog(iv(np.array([float(N)])))
    lnN1 = add(iv(np.array([1.0])), lnN)
    N3 = mul(mul(Nf, Nf), Nf)
    C2 = div(mul(mul(k("4.32"), j2), (np.full(j.shape, lnN1[0][0]), np.full(j.shape, lnN1[1][0]))), N3)
    Fs = add(add(add(A, Bv), C1), C2)
    # diag = 0.5 min(0.5, (4.0087 j^2 + max(8.13, 2E(j)))/N) 6.465/(0.8105 j^2 - 1.01)
    E = div(k("4.0386"), sub_pos(one(), div(k("3.01232"), j2)))
    twoE = mul(iv(np.full(j.shape, 2.0)), E)
    w2 = (np.maximum(twoE[0], K["8.13"][0]), np.maximum(twoE[1], K["8.13"][1]))
    Om = imin(k("0.5"), div(add(mul(k("4.0087"), j2), w2), Nf))
    diag = div(mul(mul(k("0.5"), Om), k("6.465")), sub_pos(mul(k("0.8105"), j2), k("1.01")))
    R = add(add(mul((np.full(j.shape, TD[0]), np.full(j.shape, TD[1])), Fs), div(k("2.245"), Nf)), diag)
    c = N - 1
    L = Lof(c)
    m = np.minimum(j, float(L))
    mi = iv(m)
    den = mul(mul(iv(np.full(j.shape, 2.0)), mi), isqrt4(mi))
    cR = mul(iv(np.full(j.shape, float(c))), R)
    num = add(cR, (np.full(j.shape, CEN[0]), np.full(j.shape, CEN[1])))
    return div(num, den)


# ---------------------------------------------------------------- arb version of the same formula
def q_arb(N, j, prec=128):
    ctx.prec = prec
    A_ = lambda s: arb(s)           # exact decimal strings
    N_ = arb(N); j_ = arb(j)
    M1 = math.isqrt(N // 8)
    pi = arb.pi()
    Afull = (A_("2.0048") * M1 + A_("6.845")) / N_ + 1 / arb(4 * M1)
    Asm = (A_("2.0048") * (j - 1) + A_("6.111")) / N_ + 2 * (j_ * pi / (2 * N_)).sin() ** 2 * Afull
    A = Afull
    if j <= M1:
        A = Afull if Afull.upper() <= Asm.lower() else (Asm if Asm.upper() <= Afull.lower() else Afull.min(Asm))
    x = j_ * pi / N_
    sinc = x.sin() / x
    cap = arb("0.5").min((A_("4.0087") * j * j + A_("32.72")) / N_)
    Bv = cap * (j_.log() + A_("1.2953")) / (4 * j_ * sinc)
    m = 2 * j
    if m <= 50:
        Hm = sum((arb(1) / i for i in range(1, m + 1)), arb(0))
    else:
        Hm = arb.const_euler() + arb(m).log() + 1 / arb(2 * m)
    if j <= M1:
        C1 = (A_("1.0035") * j * Hm + A_("2.036") * Hm / j) / N_ + A_("0.0269") * j * j / arb(M1 ** 3)
    elif j <= N / 8:
        C1 = A_("0.146203") * (j_.log() - A_("0.627")) / j_ + A_("0.215") / N_
    else:
        C1 = A_("0.2423") * (j_.log() - A_("0.627")) / j_
    C2 = A_("4.32") * j * j * (1 + N_.log()) / N_ ** 3
    Fs = A + Bv + C1 + C2
    E = A_("4.0386") / (1 - A_("3.01232") / (j * j))
    w2 = (2 * E).max(A_("8.13"))
    Om = arb("0.5").min((A_("4.0087") * j * j + w2) / N_)
    diag = arb("0.5") * Om * A_("6.465") / (A_("0.8105") * j * j - A_("1.01"))
    R = A_("1.032350") * Fs + A_("2.245") / N_ + diag
    L = Lof(N - 1)
    mm = min(j, L)
    den = 2 * arb(mm) * arb(mm).sqrt().sqrt()
    return ((N - 1) * R + A_("4.416697")) / den


def main():
    Nlo, Nhi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1999, 30000)
    QTOP = float(sys.argv[3]) if len(sys.argv) > 3 else 2.85
    t0 = time.time()
    best = (0.0, None, None)
    bestlo = (0.0, None, None)
    top = []
    nflag = 0
    npairs = 0
    maxwidth = 0.0
    rnd = random.Random(20261207)
    samp = []
    for N in range(Nlo, Nhi + 1):
        j = np.arange(21, N // 2 + 1, dtype=np.float64)
        lo, hi = q_interval(N, j)
        npairs += len(j)
        maxwidth = max(maxwidth, float(((hi - lo) / hi).max()))
        k = int(np.argmax(hi))
        if hi[k] > best[0]:
            best = (float(hi[k]), N, int(j[k]))
        kl = int(np.argmax(lo))
        if lo[kl] > bestlo[0]:
            bestlo = (float(lo[kl]), N, int(j[kl]))
        idx = np.nonzero(hi >= QTOP)[0]
        for i in idx:
            top.append((N, int(j[i])))
        if rnd.random() < 30000.0 / (Nhi - Nlo + 1):
            samp.append((N, int(j[rnd.randrange(len(j))])))
    print("INTERVALS: %d pairs (N, j0), N in [%d, %d]; max q_hi = %.9f at (N, j0) = (%d, %d); max q_lo = %.9f at (%d, %d); max relative width %.2e [%.0fs]" % (
        npairs, Nlo, Nhi, best[0], best[1], best[2], bestlo[0], bestlo[1], bestlo[2], maxwidth, time.time() - t0), flush=True)
    print("pairs with q_hi >= %.2f: %d" % (QTOP, len(top)), flush=True)
    # arb comparison
    pairs = [(p, "top") for p in top] + [(p, "rand") for p in samp]
    worst_ratio = 0.0
    arbmax = (0.0, None)
    nbad = 0
    for (N, j), tag in pairs:
        qa = q_arb(N, j)
        lo, hi = q_interval(N, np.array([float(j)]))
        qal, qau = float(qa.lower()), float(qa.upper())
        if not (lo[0] <= qal * (1 + 1e-12) and hi[0] >= qau * (1 - 1e-12)):
            nbad += 1
            if nbad < 10:
                print("MISMATCH N=%d j=%d: numpy [%.15f, %.15f] arb [%.15f, %.15f]" % (N, j, lo[0], hi[0], qal, qau))
        worst_ratio = max(worst_ratio, qau / hi[0])
        if qau > arbmax[0]:
            arbmax = (qau, (N, j))
    print("ARB: %d pairs (%d top, %d random): numpy interval contains arb ball (to 1e-12) in all but %d; max arb upper bound %.9f at %s; max arb_hi/numpy_hi %.12f [%.0fs]" % (
        len(pairs), len(top), len(samp), nbad, arbmax[0], arbmax[1], worst_ratio, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
