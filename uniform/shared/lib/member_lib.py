"""Ball-arithmetic library for the scaled pin system (Appendix A, computations 'the Poincare-Miranda box',
'the cell ends' and Appendix B 'right section').

Taylor models in u with Lagrange remainder over python-flint balls (200 bits), sinc/asin/atan series with tail bounds,
the scaled pin equations Fa, Fb and the parameter bundle params(u, tau, v1, v2). Library module (no command line).
"""
from flint import arb, ctx, fmpq
ctx.prec = 200
PI = arb.pi()
def A(x):
    if isinstance(x, str): return arb(fmpq(*map(int, x.split('/')))) if '/' in x else arb(x)
    return arb(x)
def sq(x):
    lo, hi = x.lower(), x.upper()
    alo, ahi = lo.abs_upper(), hi.abs_upper()
    m = alo if alo > ahi else ahi
    if lo > 0 or hi < 0:
        n_ = alo if alo < ahi else ahi
        return (n_ * n_).union(m * m)
    return arb(0).union(m * m)
def amax(x):  # upper bound of |x| as arb point
    return x.abs_upper()
def fl(x, d=8):
    """outward-rounded [lo, hi] string"""
    s = 10 ** d
    L = (x.lower() * s).floor(); H = (x.upper() * s).ceil()
    li = L.mid().floor() ; hi = H.mid().ceil()
    def toint(a):
        t = str(a.mid().str(60, radius=False)).split('.')[0]
        return int(t)
    # robust: use fmpz via unique_fmpz when exact
    try:
        li = int(L.unique_fmpz()); hi_ = int(H.unique_fmpz())
    except Exception:
        li = toint(L.mid().floor()); hi_ = toint(H.mid().ceil())
    def f(i): 
        sg = '-' if i < 0 else ''; i = abs(i); return "%s%d.%0*d" % (sg, i // s, d, i % s)
    return "[%s, %s]" % (f(li), f(hi_))
# ---- series helpers (balls), |z| must be <= 1 ----
def pmball(b):  # ball [-b, b] from nonneg arb bound b
    b = b.abs_upper(); return arb(0).union(b) - arb(0).union(b)
def sinc_d(z, k, J=14):
    """k-th derivative of sinc at ball z (k=1,2) via series; requires |z|<=1.5"""
    from math import factorial
    zm = z.abs_upper(); z2 = sq(z); tot = arb(0)
    for j in range(1, J):
        if k == 1: co = arb((-1) ** j * 2 * j) / factorial(2 * j + 1); pw_ = z * (z2 ** (j - 1))
        else: co = arb((-1) ** j * 2 * j * (2 * j - 1)) / factorial(2 * j + 1); pw_ = z2 ** (j - 1)
        tot += co * pw_
    j = J
    nxt = arb(2 * j * (2 * j - 1) if k == 2 else 2 * j) / factorial(2 * j + 1) * (zm ** (2 * j - 2 if k == 2 else 2 * j - 1))
    return tot + pmball(2 * nxt)
def a_coef(J):
    c = [arb(1)]
    for j in range(1, J + 1): c.append(c[-1] * arb((2 * j - 1) ** 2) / (2 * j * (2 * j + 1)))
    return c
_AC = a_coef(40)
def asinc(y, J=14):  # asin(y)/y, |y|<=0.2
    y2 = sq(y); ym2 = y2.abs_upper(); tot = arb(0); pw_ = arb(1)
    for j in range(J): tot += _AC[j] * pw_; pw_ = pw_ * y2
    return tot + pmball(2 * ym2 ** J)
def asinc_d(y, k, J=14):
    y2 = sq(y); ym = y.abs_upper(); tot = arb(0)
    for j in range(1, J):
        if k == 1: tot += _AC[j] * (2 * j) * y * (y2 ** (j - 1))
        else: tot += _AC[j] * (2 * j * (2 * j - 1)) * (y2 ** (j - 1))
    nxt = (2 * J * (2 * J - 1) if k == 2 else 2 * J) * ym ** (2 * J - 2 if k == 2 else 2 * J - 1)
    return tot + pmball(2 * nxt)
def a1red(y, J=14):  # (asinc(y)-1)/y^2 = sum_{j>=1} c_j y^{2j-2}, positive
    y2 = sq(y); ym2 = y2.abs_upper(); tot = arb(0); pw_ = arb(1)
    for j in range(1, J): tot += _AC[j] * pw_; pw_ = pw_ * y2
    return tot + arb(0).union(2 * ym2 ** (J - 1))
def s2red(x, J=10):  # (1-sinc x)/x^2 = sum_{j>=1} (-1)^{j+1} x^{2j-2}/(2j+1)!
    from math import factorial
    x2 = sq(x); xm2 = x2.abs_upper(); tot = arb(0); pw_ = arb(1)
    for j in range(1, J): tot += arb((-1) ** (j + 1)) / factorial(2 * j + 1) * pw_; pw_ = pw_ * x2
    return tot + pmball(2 * xm2 ** (J - 1) / factorial(2 * J + 1))
def atanc(z, J=10):  # atan(z)/z for |z|<=0.5
    z2 = sq(z); zm2 = z2.abs_upper(); tot = arb(0); pw_ = arb(1)
    for j in range(J): tot += arb((-1) ** j) / (2 * j + 1) * pw_; pw_ = pw_ * z2
    return tot + pmball(2 * zm2 ** J / (2 * J + 1))
# ---- Taylor model in u over [0,ub]: f = c0 + c1 u + u^2 r ----
class TM:
    __slots__ = ('c0', 'c1', 'r', 'cx')
    def __init__(s, cx, c0, c1=0, r=0): s.cx = cx; s.c0 = arb(c0); s.c1 = arb(c1); s.r = arb(r)
    def val(s): return s.c0 + s.c1 * s.cx.U + s.r * s.cx.U2
    def _c(s, o): return o if isinstance(o, TM) else TM(s.cx, o)
    def __add__(s, o): o = s._c(o); return TM(s.cx, s.c0 + o.c0, s.c1 + o.c1, s.r + o.r)
    __radd__ = __add__
    def __neg__(s): return TM(s.cx, -s.c0, -s.c1, -s.r)
    def __sub__(s, o): return s + (-s._c(o))
    def __rsub__(s, o): return s._c(o) - s
    def __mul__(s, o):
        o = s._c(o); U = s.cx.U; U2 = s.cx.U2
        return TM(s.cx, s.c0 * o.c0, s.c0 * o.c1 + s.c1 * o.c0,
                  s.c0 * o.r + o.c0 * s.r + s.c1 * o.c1 + U * (s.c1 * o.r + o.c1 * s.r) + U2 * s.r * o.r)
    __rmul__ = __mul__
    def app(s, f0, f1, f2):
        h = s.val(); U = s.cx.U
        return TM(s.cx, f0, f1 * s.c1, f1 * s.r + f2 * sq(s.c1 + U * s.r) / 2)
    def inv(s):
        c = s.c0; h = s.val(); return s.app(1 / c, -1 / (c * c), 2 / (h * h * h))
    def __truediv__(s, o): return s * s._c(o).inv()
    def __rtruediv__(s, o): return s._c(o).inv() * o
    def pw(s, al):
        c = s.c0; h = s.val(); al = arb(al)
        return s.app(c ** al, al * c ** (al - 1), al * (al - 1) * h ** (al - 2))
    def atan(s):
        c = s.c0; h = s.val()
        return s.app(c.atan(), 1 / (1 + c * c), -2 * h / ((1 + sq(h)) * (1 + sq(h))))
    def sinc(s):
        c = s.c0; h = s.val(); return s.app(c.sinc(), sinc_d(c, 1), sinc_d(h, 2))
    def asinc(s):
        c = s.c0; h = s.val(); return s.app(asinc(c), asinc_d(c, 1), asinc_d(h, 2))
class Ctx:
    """u in [0,ub] (expansion about 0) or u in [u0-dl,u0+dl] (expansion about u0)"""
    def __init__(s, ub=None, u0=None, dl=None):
        s.u0 = None if u0 is None else A(u0)
        if u0 is None: s.U = arb(0).union(A(ub)); s.U2 = arb(0).union(A(ub) * A(ub))
        else: s.U = A(-A(dl)).union(A(dl)) if False else (-A(dl)).union(A(dl)); s.U2 = arb(0).union(A(dl) * A(dl))
    def var(s): return TM(s, 0 if s.u0 is None else s.u0, 1, 0)
    def c(s, v): return TM(s, v)
    def uball(s): return s.U if s.u0 is None else s.u0 + s.U
def imul(a, b):
    al, ah, bl, bh = a.lower(), a.upper(), b.lower(), b.upper()
    c = [al * bl, al * bh, ah * bl, ah * bh]
    lo = c[0]; hi = c[0]
    for z in c[1:]:
        if z < lo: lo = z
        if z > hi: hi = z
    return lo.union(hi)
def urange(i, N, ub="1/1000"):
    return (A(ub) * i / N).union(A(ub) * (i + 1) / N)
# ---- plain ball parameter set on a u-piece ----
X0 = PI * PI / 2
Y0 = X0 * (PI * (arb(3).sqrt() - 1) / 2).tan()
S3 = arb(3).sqrt()
V1B = A("2985/100").union(A("3643/100")); V2B = A("-2741/100").union(A("-1239/100"))
def vth(t, x, sig, q, ttau=None):
    """vartheta(t) = sqrt(t) sinc(x) q asinc(sig q sqrt t) for ball t>=0"""
    st = t.sqrt(); return st * x.sinc() * q * asinc(sig * q * st)
def params(u, tau, V1=V1B, V2=V2B):
    P = {}
    P['u'] = u; x = u * PI / 2; P['x'] = x; P['sx'] = x.sinc(); sig = x * P['sx']; P['sig'] = sig
    P['kap'] = 1 + tau * sig * sig; P['q'] = 1 / P['kap'].sqrt(); P['tau'] = tau
    P['X'] = X0 + imul(u, V1); P['Y'] = Y0 + imul(u, V2)
    P['thb'] = vth(arb(3), x, sig, P['q']); P['e'] = P['thb'] + imul(P['Y'], u) / PI
    P['r'] = 1 + P['X'] * u * u
    return P
# ---- node-equation pieces (plain balls on a u-piece) ----
def Aterm(P, p):
    u = P['u']; z = u * p * PI / 2; sc = z.sinc(); W = P['X'] + p * p * PI * PI / 2 * sc * sc
    return W / (PI * p * (u * p * PI).sinc())
def Nfun(P, k, vt):
    """2Phi(theta)-(k+2)pi at vartheta=vt (> e), k>=1"""
    u = P['u']; e = P['e']; p1 = vt - e; p2 = vt + e
    assert p1.lower() > 0
    a1 = Aterm(P, p1); a2 = Aterm(P, p2)
    return PI * (vt - k) + u * PI * vt - 2 * (u * a1).atan() - 2 * (u * a2).atan()
def Gred(P, k):   # (vartheta(k^2)-k)/(k u^2)
    x = P['x']; sx = P['sx']; q = P['q']; sig = P['sig']; tau = P['tau']
    y = sig * q * k; a = asinc(y); a1r = a1red(y); z = tau * sig * sig
    rho = arb("0.5") - (arb(3) / 8) * arb(0).union(z.abs_upper())
    rho = rho.union(arb("0.5"))
    return (PI * PI / 4) * (-s2red(x) * q * a - sx * sx * tau * rho * a + sx * sx * q * q * k * k * a1r)
def Nlow(P, k):   # N_k(vartheta(k^2))/u  (should be <0)
    u = P['u']; e = P['e']; vt = vth(arb(k * k), P['x'], P['sig'], P['q'])
    p1 = vt - e; p2 = vt + e; a1 = Aterm(P, p1); a2 = Aterm(P, p2)
    return PI * u * k * Gred(P, k) + PI * vt - 2 * a1 * atanc(u * a1) - 2 * a2 * atanc(u * a2)
def Bf(P, z): return (z.sin() / (P['r'] + z.cos())).atan()
def Psi(P, w):
    u = P['u']; e = P['e']; return (1 + u) * PI * w - 2 * Bf(P, PI * u * (w + e)) - 2 * Bf(P, PI * u * (w - e))
def Bsc(P, p):
    z = PI * P['u'] * p; sc = z.sinc(); den = P['r'] + z.cos(); rho = z * sc / den
    return PI * p * sc / den * atanc(rho)
def Psilow(P, m):  # (Psi(w(m^2))-m pi)/u
    u = P['u']; e = P['e']; w = vth(arb(m * m), P['x'], P['sig'], P['q'])
    return PI * u * m * Gred(P, m) + PI * w - 2 * (Bsc(P, w + e) + Bsc(P, w - e))
