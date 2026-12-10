#!/usr/bin/env python3
"""Second implementation of the constants of Lemma 'neighbour envelope' (Appendix B), written from the statement only.

Part A: rigorous upper (and lower) enclosures of
   A_q = int_q^{q+1} sigma(v) dv,
   sigma(v) = sup{|sin z|/z : z in [pi(1-eps) sqrt v, pi(1+1e-5) sqrt v]},
   eps = 1 - (1999/2000)(1 - 5e-7),
and C(q) = 2 f E Xbar/((Xbar-q-1) sinc(a_max)) A_q for q = 0,3,8,15,24, two values of f.
Part B: ball checks of the small numeric claims (a)-(e) of the proof of that lemma.

All arithmetic in arb balls (python-flint), 128 bits. Every printed upper bound is the
ball's upper end rounded UP to the printed decimals; every printed lower bound is rounded DOWN.

Usage: python3 neighbour_envelope_2.py --part A --pieces 4000 16000 --out FILE
       python3 neighbour_envelope_2.py --part B --out FILE
"""
import argparse
import sys
from fractions import Fraction
from math import ceil, floor

from flint import arb, ctx

ctx.prec = 128

PI = arb.pi()
ONE = arb(1)
EPS = ONE - arb(1999) / arb(2000) * (ONE - arb("5e-7"))
LFAC = PI * (ONE - EPS)          # lower z-factor:  z >= LFAC sqrt v
UFAC = PI * (ONE + arb("1e-5"))  # upper z-factor:  z <= UFAC sqrt v
XBAR = arb("440.8")
E = ONE + arb("1e-5")
NMIN = arb("1.62e6")
AMAX = 2 * (arb(26) / NMIN).sqrt().asin()
QS = [0, 3, 8, 15, 24]
CLAIM_A = {0: "0.406632", 3: "0.068152", 8: "0.029230", 15: "0.016420", 24: "0.010619"}
CLAIM_C = {0: "0.818899", 3: "0.138192", 8: "0.059956", 15: "0.034234", 24: "0.022621"}


def exact_frac(x):
    """exact arb (radius 0) -> Fraction"""
    m, e = x.man_exp()
    m, e = int(m), int(e)
    return Fraction(m) * (Fraction(2) ** e) if e >= 0 else Fraction(m, 2 ** (-e))


def fmt(k, d):
    s = "-" if k < 0 else ""
    k = abs(k)
    ip, fp = divmod(k, 10 ** d)
    return f"{s}{ip}.{str(fp).zfill(d)}"


def up(x, d=6):
    """decimal string >= every point of ball x"""
    return fmt(ceil(exact_frac(x.upper()) * 10 ** d), d)


def dn(x, d=6):
    """decimal string <= every point of ball x"""
    return fmt(floor(exact_frac(x.lower()) * 10 ** d), d)


def le(x, y):
    """rigorous x <= y (True only if proved)"""
    return bool(x.upper() <= y.lower())


def piece_bounds(v0, v1):
    """v0 < v1 exact arbs. Returns (crude_up, refined_up, low) for sup/inf of sigma on [v0, v1].
    crude: min(1, sup|sin(H)| / inf H) with H the z-hull [LFAC sqrt v0, UFAC sqrt v1].
    refined: if sup H <= pi, |sin z|/z = sinc z is decreasing on (0, pi], so sup = sinc(inf H)
      (= 1 if inf H = 0); else the crude bound.
    low: lower bound of inf_{v in piece} sigma(v) >= inf |sin z|/z at z = pi sqrt v
      (pi sqrt v lies in [LFAC sqrt v, UFAC sqrt v]) >= inf|sin(H0)|/sup H0, H0 = [pi sqrt v0, pi sqrt v1]."""
    zlo = LFAC * v0.sqrt()
    zhi = UFAC * v1.sqrt()
    zlo_l = zlo.lower()
    H = zlo.union(zhi)
    if zlo_l > 0:
        crude = H.sin().abs_upper() / zlo_l
        crude = arb(crude.upper())
        if crude.lower() > 1:
            crude = ONE
    else:
        crude = ONE
    if le(zhi, PI):
        if zlo_l > 0:
            refined = arb((zlo.sin() / zlo).upper())
            # zlo is a thin ball; sinc decreasing => sup over [zlo_l, ...] = sinc(zlo_l) <= upper of ball
            # (ball zlo contains zlo_l's neighbourhood only if radius covers it; use zlo_l itself to be safe)
            r2 = arb((zlo_l.sin() / zlo_l).upper())
            refined = r2 if r2.upper() > refined.upper() else refined
            if refined.lower() > 1:
                refined = ONE
        else:
            refined = ONE
    else:
        refined = crude
    h0lo = PI * v0.sqrt()
    h0hi = PI * v1.sqrt()
    H0 = h0lo.union(h0hi)
    s_low = H0.sin().abs_lower()
    low = arb((s_low / h0hi.upper()).lower()) if s_low > 0 else arb(0)
    if low < 0:
        low = arb(0)
    return crude, refined, low


def A_enclose(q, K):
    h = ONE / K
    sc = arb(0)
    sr = arb(0)
    sl = arb(0)
    for k in range(K):
        v0 = arb(q) + arb(k) / K
        v1 = arb(q) + arb(k + 1) / K
        # make v0, v1 exact lower/upper ends (outward)
        v0 = arb(v0.lower()) if v0.lower() >= 0 else arb(0)
        v1 = arb(v1.upper())
        c, r, l = piece_bounds(v0, v1)
        w_up = arb((v1 - v0).upper())
        w_lo = arb((arb(q) + arb(k + 1) / K - (arb(q) + arb(k) / K)).lower())
        sc += w_up * c
        sr += w_up * r
        sl += w_lo * l
    return sc, sr, sl


def Cfac(q, f):
    return 2 * f * E * XBAR / ((XBAR - q - 1) * (AMAX.sin() / AMAX))


def part_A(pieces, out):
    w = out.write
    w(f"# neighbour envelope, part A; prec {ctx.prec} bits; pieces {pieces}\n")
    w(f"# eps in [{dn(EPS, 12)}, {up(EPS, 12)}]; a_max in [{dn(AMAX, 12)}, {up(AMAX, 12)}];"
      f" sinc(a_max) in [{dn(AMAX.sin() / AMAX, 12)}, {up(AMAX.sin() / AMAX, 12)}]\n")
    w("# A_q: crude = min(1, sup|sin(z-hull)|/inf z) per piece; refined = crude except sinc(inf z) where"
      " z-hull <= pi; low = rigorous LOWER bound of A_q (sigma(v) >= sinc(pi sqrt v))\n")
    out.flush()
    best = {}
    for K in pieces:
        for q in QS:
            sc, sr, sl = A_enclose(q, K)
            b = sr if sr.upper() < sc.upper() else sc
            if q not in best or b.upper() < best[q].upper():
                best[q] = b
            ok = le(b, arb(CLAIM_A[q]))
            w(f"K={K} q={q:2d}  A_q <= crude {up(sc, 9)}  refined {up(sr, 9)}  | A_q >= {dn(sl, 9)}"
              f"  | 6dp up: crude {up(sc)} refined {up(sr)} | claim {CLAIM_A[q]} >= best: {ok}\n")
            out.flush()
    w("\n# C_p = Cfac(q) * A_q (upper), q = p^2-1, A_q = best rigorous upper bound above\n")
    for fs in ["1.004624", "1.0046243"]:
        f = arb(fs)
        for p, q in enumerate(QS, start=1):
            C = Cfac(q, f) * best[q]
            Cc = Cfac(q, f) * arb(CLAIM_A[q])  # C from the claimed A_q
            ok = le(C, arb(CLAIM_C[q]))
            okc = le(Cc, arb(CLAIM_C[q]))
            w(f"f={fs:9s} p={p} q={q:2d}  factor <= {up(Cfac(q, f), 9)}  C_p <= {up(C, 9)} (6dp up {up(C)})"
              f"  | from claimed A: C <= {up(Cc, 9)} (6dp up {up(Cc)}) | claim {CLAIM_C[q]}:"
              f" >= ours {ok}, >= from-claimed-A {okc}\n")
            out.flush()
    w("# done A\n")


def part_B(out):
    w = out.write
    w(f"# neighbour envelope, part B; prec {ctx.prec} bits\n")
    U = ONE / 2000
    S = (PI * U / 2).sin()  # sin(pi u/2) at u = 1/2000; s(u) increasing on (0, 1/2000]
    # n >= 1.62e6
    nlow = ONE / S ** 2
    w(f"(0) n >= 1/sin^2(pi u/2) >= 1/sin^2(pi/4000) >= {dn(nlow, 3)} >= 1.62e6: {le(arb('1.62e6'), nlow)}\n")
    # (a)
    for Xs in ["4.973", "4.97214"]:
        X = arb(Xs)
        k0 = X * U ** 2 / 2  # kappa_0 = e/(2+e) <= e/2 for e >= 0; e = X u^2 increasing in u
        w(f"(a) X<={Xs}: kappa_0 <= X u^2/2 <= {up(k0, 13)} ; <= 6.2e-7: {le(k0, arb('6.2e-7'))} ;"
          f" <= 6.22e-7: {le(k0, arb('6.22e-7'))}\n")
    Xneed = arb("6.2e-7") * 2 / U ** 2
    w(f"(a) X u^2/2 <= 6.2e-7 for all u <= 1/2000 needs X <= {dn(Xneed, 6)}\n")
    # (b)
    eta = arb("0.0028")
    d = (AMAX + eta) / 2  # max |psi/2 - pi/2| over psi in [pi - a_max - eta, pi + eta]
    csc2 = 1 / d.cos() ** 2
    csc2_0 = 1 / (AMAX / 2).cos() ** 2
    w(f"(b) max csc^2(psi/2) = 1/cos^2((a_max+eta)/2) in [{dn(csc2, 10)}, {up(csc2, 10)}] ;"
      f" <= 1.00001: {le(csc2, arb('1.00001'))} ; <= 1.00003: {le(csc2, arb('1.00003'))}\n")
    w(f"(b) even with eta=0: 1/cos^2(a_max/2) = 1/(1-26/1.62e6) >= {dn(csc2_0, 10)} ; <= 1.00001: {le(csc2_0, arb('1.00001'))}\n")
    for K0 in ["6.2e-7", "6.2163e-7"]:
        k1 = arb(K0) * csc2
        w(f"(b->ii) kappa_1 = kappa_0 * max csc^2 <= {K0} * {up(csc2, 10)} <= {up(k1, 13)} ; <= 6.3e-7: {le(k1, arb('6.3e-7'))}\n")
    # (c) arcsin(y)/y increasing in y on (0,1]; y = sqrt(v/n) <= sqrt(xmax)
    for xs in ["1.6e-5", str(26) + "/1.62e6"]:
        xm = arb("1.6e-5") if xs == "1.6e-5" else arb(26) / NMIN
        y = xm.sqrt()
        r = y.asin() / y
        w(f"(c) v/n <= {xs}: a/(2 sqrt(v/n)) = asin(y)/y <= {up(r, 12)} ; <= 1+2.7e-6: {le(r, ONE + arb('2.7e-6'))}"
          f" ; lower side asin(y) >= y (standard)\n")
    w(f"(c) v <= q+1 <= 25, n >= 1.62e6: v/n <= {up(arb(25) / NMIN, 10)} <= 1.6e-5: {le(arb(25) / NMIN, arb('1.6e-5'))}\n")
    # (d)
    x = PI * U / 2
    r1 = (ONE + S ** 2).sqrt()  # sqrt(n) <= sqrt(1/s^2 + 1) = sqrt(1+s^2)/s, s increasing
    r2 = x / x.sin()            # 1/sin x = (x/sin x)/x, x/sin x increasing on (0, pi)
    w(f"(d) sqrt(1+sin^2(pi u/2)) <= {up(r1, 12)} ; <= 1+3.1e-7: {le(r1, ONE + arb('3.1e-7'))}\n")
    w(f"(d) (pi u/2)/sin(pi u/2) <= {up(r2, 12)} ; <= 1+1.1e-7: {le(r2, ONE + arb('1.1e-7'))}\n")
    # (e)
    lowfac = ONE / ((ONE + arb("3.1e-7")) * (ONE + arb("1.1e-7")))
    w(f"(e) lower: Psi >= N a >= 2N sqrt(v)/sqrt(n) >= 2N sqrt(v) / [(1+3.1e-7)(1+1.1e-7) 2(N+1)/pi]"
      f" = pi (N/(N+1)) sqrt(v) * L,  L = 1/((1+3.1e-7)(1+1.1e-7)) >= {dn(lowfac, 12)} ; >= 1-5e-7: {le(ONE - arb('5e-7'), lowfac)}\n")
    w("(e) and N/(N+1) >= 1999/2000 for N >= 1999, so Psi >= pi (1999/2000)(1-5e-7) sqrt v = pi (1-eps) sqrt v\n")
    k1 = arb("6.3e-7")
    upfac = (ONE + arb("2.7e-6"))
    w(f"(e) upper: Psi <= (N+2 kappa_1) a <= (N+2 kappa_1) 2 sqrt(v) sin(pi u/2) (1+2.7e-6) <= ((N+2kappa_1)/(N+1)) pi sqrt(v) (1+2.7e-6)"
      f" <= pi sqrt(v) (1+2.7e-6) since 2 kappa_1 <= 1.26e-6 < 1 ; 1+2.7e-6 <= 1+1e-5: {le(upfac, ONE + arb('1e-5'))}\n")
    w("(e) (uses 1/sqrt(n) <= sin(pi u/2) from n >= 1/sin^2(pi u/2), and sin(pi u/2) <= pi u/2 = pi/(2(N+1)))\n")
    w("# done B\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--pieces", type=int, nargs="*", default=[4000, 16000])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as out:
        if a.part == "A":
            part_A(a.pieces, out)
        else:
            part_B(out)
    sys.stdout.write(open(a.out).read())


if __name__ == "__main__":
    main()
