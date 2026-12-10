"""Poincare-Miranda box for the member's pin pair (Computation 'the pin box by the Poincare-Miranda theorem', Appendix A).

Scaled pin equations Ha = Fa/u^2, Hb = Fb/u with X = X0 + u v1, Y = Y0 + u v2, evaluated in ball arithmetic as order-1
Taylor models in u with rigorous Lagrange remainder (python-flint, 200 bits). On each (u-piece, tau-piece) the signs of Ha
on v1 = lo/hi and of Hb on v2 = lo/hi are certified for all other variables in their ranges; this gives existence of a
zero (Poincare-Miranda). 'all' covers u in (0, 1/1000]: domain 0 is [0, 1/2000] expanded at 0, domains 1..12 are 12 geometric steps (ratio 17/16) up to about 1/1000.
Usage: python3 pm_box.py all K i0 i1       (K tau-pieces, domains i0..i1-1; the note's run is: all 32 0 13)
       python3 pm_box.py pieces UB K m1 m2 (single domain UB, margins m1, m2)
Prints per domain: DOM index, domain, failed pieces ('bad'), the union box V1, V2 of the piece boxes, largest margins.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
X0 = PI * PI / 2
Y0 = X0 * (PI * (arb(3).sqrt() - 1) / 2).tan()
S3 = arb(3).sqrt()
def Aterm(cx, u, X, p):   # a(p) = W/(pi p S), W = X + pi^2 p^2/2 sinc^2(pi u p/2), S = sinc(pi u p)
    W = X + (p * p) * (PI * PI / 2) * (u * p * (PI / 2)).sinc() * (u * p * (PI / 2)).sinc()
    return W / (p * (u * p * PI).sinc() * PI)
def build(cx, tau, v1, v2):
    u = cx.var(); X = u * v1 + X0; Y = u * v2 + Y0
    x = u * (PI / 2); sx = x.sinc(); sig = x * sx
    q = (1 + sig * sig * tau).pw(arb(-1) / 2)
    def th(kk):   # vartheta at t=kk^2 (kk arb)
        y = sig * q * kk
        return sx * q * y.asinc() * kk
    tha = th(arb(1)); thb = th(S3)
    e = thb + Y * u / PI
    a1 = Aterm(cx, u, X, e - tha); a2 = Aterm(cx, u, X, e + tha)
    Fa = (1 + u) * tha * PI - PI + (u * a1).atan() * 2 - (u * a2).atan() * 2
    Z = Y * u * u
    R = Y * Z.sinc() * 1 / (X + Y * Y * u * u * ((Z * 0.5).sinc() * (Z * 0.5).sinc()) / 2) if False else (Y * Z.sinc()) / (X + (Y * Y * u * u) * ((Z / 2).sinc() * (Z / 2).sinc()) / 2)
    ab = Aterm(cx, u, X, thb + e)
    Fb = (1 + u) * thb * PI - PI - R.atan() * 2 - (u * ab).atan() * 2
    return Fa, Fb, tha, thb, e, X, Y, u, sx, sig, q
def mkctx(dom):   # dom = "ub" or "u0,dl"
    if ',' in dom: u0, dl = dom.split(','); return Ctx(u0=u0, dl=dl)
    return Ctx(ub=dom)
def H(dom, tau, v1, v2, verbose=False):
    cx = mkctx(dom); Fa, Fb = build(cx, tau, v1, v2)[:2]
    if cx.u0 is None: return Fa.r, Fb.c1 + cx.U * Fb.r, (Fa, Fb)
    ub = cx.uball()
    return Fa.val() / (ub * ub), Fb.val() / ub, (Fa, Fb)
if __name__ == "__main__" and sys.argv[1] not in ("pieces", "all"):
    ub = sys.argv[1]; t0, t1 = sys.argv[2], sys.argv[3]
    a1, b1, a2, b2 = sys.argv[4:8]
    tau = arb(A(t0)).union(A(t1)); V1 = A(a1).union(A(b1)); V2 = A(a2).union(A(b2))
    ok = True
    for name, v1, v2, want in (("Ha@v1lo", A(a1), V2, -1), ("Ha@v1hi", A(b1), V2, 1)):
        h, _, (Fa, Fb) = H(ub, tau, v1, v2)
        print(name, fl(h, 6), "Fa.c0", fl(Fa.c0, 12), "Fa.c1", fl(Fa.c1, 12)); ok &= (h.upper() < 0 if want < 0 else h.lower() > 0)
    for name, v1, v2, want in (("Hb@v2lo", V1, A(a2), 1), ("Hb@v2hi", V1, A(b2), -1)):
        _, h, (Fa, Fb) = H(ub, tau, v1, v2)
        print(name, fl(h, 6), "Fb.c0", fl(Fb.c0, 12)); ok &= (h.upper() < 0 if want < 0 else h.lower() > 0)
    print("PM_OK", ok, "ub", ub, "tau", t0, t1, "V1", a1, b1, "V2", a2, b2)
def pieces(ub, K, m1, m2, quiet=True, adaptive=False):
    res = []
    for i in range(K):
        t0 = "%d/%d" % (i, K); t1 = "%d/%d" % (i + 1, K)
        f0 = i / K; f1 = (i + 1) / K
        lo1 = 29.9767 + 6.1497 * f0 - m1; hi1 = 29.9767 + 6.1497 * f1 + m1
        lo2 = -26.8012 + 13.5069 * f0 - m2; hi2 = -26.8012 + 13.5069 * f1 + m2
        s = lambda z: "%d/1000" % round(z * 1000)
        tau = A(t0).union(A(t1)); V1 = A(s(lo1)).union(A(s(hi1))); V2 = A(s(lo2)).union(A(s(hi2)))
        out = []
        h1, _, _ = H(ub, tau, A(s(lo1)), V2); h2, _, _ = H(ub, tau, A(s(hi1)), V2)
        _, g1, _ = H(ub, tau, V1, A(s(lo2))); _, g2, _ = H(ub, tau, V1, A(s(hi2)))
        ok = h1.upper() < 0 and h2.lower() > 0 and g1.lower() > 0 and g2.upper() < 0
        res.append((ok, lo1, hi1, lo2, hi2))
        print(i, "ok" if ok else "FAIL", "V1 [%.3f,%.3f] V2 [%.3f,%.3f]" % (lo1, hi1, lo2, hi2), "Ha", fl(h1, 3), fl(h2, 3), "Hb", fl(g1, 3), fl(g2, 3))
    return res
if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "pieces":
    pass
if __name__ == "__main__" and sys.argv[1] == "pieces":
    res = pieces(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
    print("ALL_OK", all(r[0] for r in res), "hull V1 [%.3f,%.3f] V2 [%.3f,%.3f]" % (min(r[1] for r in res), max(r[2] for r in res), min(r[3] for r in res), max(r[4] for r in res)))
MARG = [(0.12, 0.35), (0.2, 0.6), (0.3, 0.9), (0.45, 1.3), (0.6, 1.7), (0.8, 2.2)]
def domains():
    d = ["1/2000"]
    from fractions import Fraction as F
    for i in range(12):
        e = F(1, 2000) * F(17, 16) ** i
        d.append("%d/%d,%d/%d" % ((e * F(33, 32)).numerator, (e * F(33, 32)).denominator, (e / 32).numerator, (e / 32).denominator))
    return d
def solve_piece(dom, i, K):
    t0 = "%d/%d" % (i, K); t1 = "%d/%d" % (i + 1, K); f0 = i / K; f1 = (i + 1) / K
    tau = A(t0).union(A(t1)); s = lambda z: "%d/1000" % round(z * 1000)
    for (m1, m2) in MARG:
        lo1 = 29.9767 + 6.1497 * f0 - m1; hi1 = 29.9767 + 6.1497 * f1 + m1
        lo2 = -26.8012 + 13.5069 * f0 - m2; hi2 = -26.8012 + 13.5069 * f1 + m2
        V1 = A(s(lo1)).union(A(s(hi1))); V2 = A(s(lo2)).union(A(s(hi2)))
        h1, _, _ = H(dom, tau, A(s(lo1)), V2); h2, _, _ = H(dom, tau, A(s(hi1)), V2)
        if not (h1.upper() < 0 and h2.lower() > 0): continue
        _, g1, _ = H(dom, tau, V1, A(s(lo2))); _, g2, _ = H(dom, tau, V1, A(s(hi2)))
        if g1.lower() > 0 and g2.upper() < 0: return (lo1, hi1, lo2, hi2, (m1, m2))
    return None
if __name__ == "__main__" and sys.argv[1] == "all":
    K = int(sys.argv[2]); ds = domains(); lo = int(sys.argv[3]); hi = int(sys.argv[4])
    for di in range(lo, min(hi, len(ds))):
        dom = ds[di]; res = [solve_piece(dom, i, K) for i in range(K)]
        bad = [i for i, r in enumerate(res) if r is None]
        good = [r for r in res if r]
        print("DOM", di, dom, "bad", bad, "V1 [%.3f,%.3f] V2 [%.3f,%.3f]" % (min(r[0] for r in good), max(r[1] for r in good), min(r[2] for r in good), max(r[3] for r in good)) if good else "", "maxmarg", max(r[4] for r in good), flush=True)
