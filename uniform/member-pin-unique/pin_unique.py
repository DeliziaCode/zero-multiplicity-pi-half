"""Uniqueness of the pin pair (Computation 'the Jacobian of the pin equations' and Lemma 'uniqueness of the pin pair', Appendix A).

Claim certified: for every u in (0, 1/2000] and tau in [0,1], the pin equations (G1, G2) of Lemma 'the scaled system' have at
most one zero with (v_X, v_Y) in the box [29,37] x [-30,-10], where X = X0 + u v_X, Y = Y0 + u v_Y.
Method: the Jacobian d(G1, G2)/d(X, Y) is enclosed in ball arithmetic (python-flint arb, 200 bits, outward rounding) over the box,
u in a piece of [0, 1/2000] and tau in [0,1] (first-order forward-mode automatic differentiation in (X, Y); no division by u, so
the pieces containing u = 0 are evaluated directly). The 2 x 2 interval determinant a*d - b*c (independent entries) must exclude 0
on every piece; then every real matrix in the interval Jacobian is nonsingular and the mean value theorem, row by row, gives
injectivity on the convex set {(X0 + u v_X, Y0 + u v_Y) : v in box} for each fixed (u, tau).
Formulas, with a = s phi_1/pi, b = s phi_2/pi, e = b + Y u/pi:
  G1 = (pi/2)(a-1)/u + (pi/2) a + H(e-a) U(u H(e-a)) - H(e+a) U(u H(e+a))
  G2 = (pi/2) b (1+u) - arctan K(Y) - pi/2 - u H(b+e) U(u H(b+e))
  H(p) = X/(pi p sinc(pi p u)) + (pi p/2) sinc(pi p u/2)/cos(pi p u/2),  K(W) = W sinc(W u^2) / (X + (W^2 u^2/2) sinc^2(W u^2/2)).
Usage: python3 pin_unique.py NU [VXlo VXhi VYlo VYhi] [UB]     (the note's run: NU = 50; environment TAUSPLIT=k splits tau into k pieces)
Prints: the box, the first/last piece (and any failing piece), the hulls of the four entries and of the determinant, 'DET_NONZERO_ALL'.
"""
import sys, os
from flint import arb, ctx, fmpq
from math import factorial
ctx.prec = 200
PI = arb.pi()

def Q(s):
    if '/' in s:
        p, q = s.split('/'); return arb(fmpq(int(p), int(q)))
    return arb(fmpq(*(int(t) for t in _dec(s))))
def _dec(s):  # exact decimal string -> (num, den)
    neg = s.startswith('-'); s = s.lstrip('-')
    if '.' in s:
        i, f = s.split('.'); num = int(i + f); den = 10 ** len(f)
    else:
        num = int(s); den = 1
    return (-num if neg else num, den)
def hull(lo, hi): return lo.union(hi)
def pm(r):  # ball [-r, r], r >= 0 an arb upper bound
    r = r.abs_upper(); return (-r).union(r)

# ---- elementary functions with series where the argument contains 0 ----
def sincd(z, J=8):
    """derivative of sinc at ball z, |z| <= 1: sum_{j>=1} (-1)^j 2j z^(2j-1)/(2j+1)!; alternating with
    decreasing terms for |z|<=1, tail bounded by the first omitted term."""
    zm = z.abs_upper(); assert zm < 1
    tot = arb(0)
    for j in range(1, J):
        tot += arb((-1) ** j * 2 * j) / factorial(2 * j + 1) * z ** (2 * j - 1)
    return tot + pm(arb(2 * J) / factorial(2 * J + 1) * zm ** (2 * J - 1))
def asinc(y, J=12):
    """arcsin(y)/y = sum_j c_j y^(2j), c_j = binom(2j,j)/(4^j (2j+1)) <= 1; |y| <= 1/2;
    tail <= y^(2J)/(1-y^2) <= 2 y^(2J)."""
    ym = y.abs_upper(); assert ym < 0.5
    tot = arb(0); c = arb(1); y2 = y * y
    for j in range(J):
        if j > 0: c = c * arb((2 * j - 1) * 2 * j) / (4 * j * j) * arb(2 * j - 1) / (2 * j + 1)
        tot += c * y2 ** j
    return tot + pm(2 * ym ** (2 * J))

# ---- first-order AD in (X, Y) ----
class D:
    __slots__ = ('v', 'dx', 'dy')
    def __init__(s, v, dx=0, dy=0): s.v = arb(v); s.dx = arb(dx); s.dy = arb(dy)
    @staticmethod
    def c(o): return o if isinstance(o, D) else D(o)
    def __add__(s, o): o = D.c(o); return D(s.v + o.v, s.dx + o.dx, s.dy + o.dy)
    __radd__ = __add__
    def __neg__(s): return D(-s.v, -s.dx, -s.dy)
    def __sub__(s, o): return s + (-D.c(o))
    def __rsub__(s, o): return D.c(o) - s
    def __mul__(s, o):
        o = D.c(o); return D(s.v * o.v, s.dx * o.v + s.v * o.dx, s.dy * o.v + s.v * o.dy)
    __rmul__ = __mul__
    def chain(s, f, fp): return D(f, fp * s.dx, fp * s.dy)
    def inv(s): return s.chain(1 / s.v, -1 / (s.v * s.v))
    def __truediv__(s, o): return s * D.c(o).inv()
    def __rtruediv__(s, o): return D.c(o) * s.inv()
def dsinc(z): return z.chain(z.v.sinc(), sincd(z.v))
def dcos(z): return z.chain(z.v.cos(), -z.v.sin())
def datan(z): return z.chain(z.v.atan(), 1 / (1 + z.v * z.v))

def Hfun(p, X, u):
    """H(p) as a D (p, X are D's; u an arb ball)."""
    z = p * (PI * u)
    return X / (PI * p * dsinc(z)) + (PI / 2) * p * dsinc(z * arb(0.5)) / dcos(z * arb(0.5))
def atanH_over_u_grad(Hd, u):
    """(X,Y)-gradient of H U(uH) = arctan(uH)/u: grad(H)/(1 + u^2 H^2)."""
    g = 1 + (u * Hd.v) ** 2
    return Hd.dx / g, Hd.dy / g

def jacobian(u, tau, VX, VY):
    X0 = PI * PI / 2
    Y0 = X0 * (PI * (arb(3).sqrt() - 1) / 2).tan()
    X = D(X0 + u * VX, 1, 0)
    Y = D(Y0 + u * VY, 0, 1)
    x = PI * u / 2; sig = (x).sin(); lam = 1 / (1 + tau * sig * sig).sqrt()
    a = lam * x.sinc() * asinc(sig * lam)
    b = arb(3).sqrt() * lam * x.sinc() * asinc(arb(3).sqrt() * sig * lam)
    e = b + Y * (u / PI)  # D
    pm1 = e - a; pp1 = e + a
    assert pm1.v.lower() > 0 and (PI * pp1.v * u).upper() < 1
    H1 = Hfun(pm1, X, u); H2 = Hfun(pp1, X, u)
    g1x, g1y = atanH_over_u_grad(H1, u); g2x, g2y = atanH_over_u_grad(H2, u)
    M11 = g1x - g2x; M12 = g1y - g2y
    # G2 = (pi/2) b (1+u) - arctan K(Y) - pi/2 - arctan(u H(b+e))
    W = Y; Wu2 = W * (u * u)
    K = W * dsinc(Wu2) / (X + (W * W) * (u * u / 2) * dsinc(Wu2 * arb(0.5)) * dsinc(Wu2 * arb(0.5)))
    aK = datan(K)
    assert (PI * (b + e).v * u).upper() < 1 and X.v.lower() > 0
    Hb = Hfun(b + e, X, u)
    aH = datan(Hb * u)
    M21 = -aK.dx - aH.dx; M22 = -aK.dy - aH.dy
    return M11, M12, M21, M22, (a, b, e.v, X.v, Y.v)

def fl(x, d=6):
    return "[%s, %s]" % (x.lower().str(d + 3, radius=False), x.upper().str(d + 3, radius=False))

if __name__ == "__main__":
    NU = int(sys.argv[1])
    if len(sys.argv) >= 6:
        VX = hull(Q(sys.argv[2]), Q(sys.argv[3])); VY = hull(Q(sys.argv[4]), Q(sys.argv[5]))
        box = sys.argv[2:6]
    else:
        VX = hull(Q("29"), Q("37")); VY = hull(Q("-30"), Q("-10")); box = ["29", "37", "-30", "-10"]
    UB = Q(sys.argv[6]) if len(sys.argv) >= 7 else Q("1/2000")
    NT = int(os.environ.get("TAUSPLIT", "1"))
    print("BOX v_X [%s, %s] v_Y [%s, %s]; u in [0, %s] in %d pieces; tau in [0,1] in %d pieces; prec %d"
          % (box[0], box[1], box[2], box[3], (sys.argv[6] if len(sys.argv) >= 7 else "1/2000"), NU, NT, ctx.prec), flush=True)
    allok = True; dets = None; ent = [None] * 4
    for i in range(NU):
        u = hull(UB * i / NU, UB * (i + 1) / NU)
        for t in range(NT):
            tau = hull(arb(t) / NT, arb(t + 1) / NT)
            a_, b_, c_, d_, aux = jacobian(u, tau, VX, VY)
            det = a_ * d_ - b_ * c_
            ok = det.upper() < 0 or det.lower() > 0; allok &= ok
            dets = det if dets is None else dets.union(det)
            for k, z in enumerate((a_, b_, c_, d_)): ent[k] = z if ent[k] is None else ent[k].union(z)
            if not ok or i in (0, NU - 1) and t in (0, NT - 1):
                print("piece u%d tau%d M11 %s M12 %s M21 %s M22 %s det %s ok %s" % (i, t, fl(a_), fl(b_), fl(c_), fl(d_), fl(det), ok), flush=True)
    print("HULL M11 %s M12 %s M21 %s M22 %s" % tuple(fl(z) for z in ent))
    print("HULL det %s" % fl(dets))
    print("DET_NONZERO_ALL", allok)
