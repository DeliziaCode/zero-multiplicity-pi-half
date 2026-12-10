#!/usr/bin/env python3
"""Second-order automatic differentiation: hyper-dual numbers in the integration variable t.

DT(a, b) = a + b*eps with eps^2 = 0; a and b are objects of class AD of pin_model (value ball plus gradient over the model
parameters (X, Y, Z, xi_k, u)). This gives the second t-derivative needed by a mean-value bound over a parameter box at a
removable singularity. Library module (python-flint balls).
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pin_model as R
from pin_model import AD, arb, PI, _poly_even, rball, V_v, U_v, UD_v, D1, _D1_N, _U_N
import left_cells as C1
from flint import ctx


class DT:
    __slots__ = ("a", "b")

    def __init__(s, a, b=None):
        s.a = a if isinstance(a, AD) else AD(a)
        s.b = b if b is not None else AD(arb(0))

    @staticmethod
    def _c(o):
        if isinstance(o, DT):
            return o
        return DT(o if isinstance(o, AD) else AD(o))

    def __add__(s, o):
        o = DT._c(o); return DT(s.a + o.a, s.b + o.b)
    __radd__ = __add__

    def __sub__(s, o):
        o = DT._c(o); return DT(s.a - o.a, s.b - o.b)

    def __rsub__(s, o):
        return DT._c(o) - s

    def __neg__(s):
        return DT(-s.a, -s.b)

    def __mul__(s, o):
        o = DT._c(o); return DT(s.a * o.a, s.a * o.b + s.b * o.a)
    __rmul__ = __mul__

    def __truediv__(s, o):
        o = DT._c(o)
        q = s.a / o.a
        return DT(q, (s.b - q * o.b) / o.a)

    def __rtruediv__(s, o):
        return DT._c(o) / s


# let AD operators defer to DT
for _n in ("__add__", "__sub__", "__mul__", "__truediv__"):
    def _mk(orig):
        def f(s, o):
            if isinstance(o, DT):
                return NotImplemented
            return orig(s, o)
        return f
    setattr(AD, _n, _mk(getattr(AD, _n)))
AD.__radd__ = AD.__add__
AD.__rmul__ = AD.__mul__


def lift(x, f, f1, f2):
    """x AD or DT (arguments' value balls are x.v / x.a.v); f, f1, f2 = f, f', f'' enclosures at the value ball"""
    if isinstance(x, DT):
        g = x.a.g
        a = AD(f, [f1 * q for q in g])
        d1 = AD(f1, [f2 * q for q in g])
        return DT(a, d1 * x.b)
    return AD(f, [f1 * q for q in x.g])


def val(x):
    return x.a.v if isinstance(x, DT) else x.v


# second derivative series
_D2C = [arb((-1) ** k * 2 * k * (2 * k - 1)) / arb.fac_ui(2 * k + 1) for k in range(1, _D1_N)]


def D2(x):
    """sinc''(x) = sum_{k>=1} (-1)^k 2k(2k-1) x^{2k-2}/(2k+1)!"""
    xm = float(x.abs_upper())
    assert xm <= 4.0, xm
    N = _D1_N
    r = _poly_even(_D2C, x * x)
    rem = 2.0 * 2 * N * (2 * N - 1) * xm ** (2 * N - 2) / math.factorial(2 * N + 1)
    return r + rball(rem)


_UD2C = [arb((-1) ** k * 2 * k * (2 * k - 1)) / (2 * k + 1) for k in range(1, _U_N)]


def U2_s(z):
    """U''(z), U(z) = atan(z)/z"""
    if float(z.abs_upper()) > 0.3:
        U = z.atan() / z
        U1 = (1 / (1 + z * z) - U) / z
        return -2 / ((1 + z * z) * (1 + z * z)) - 2 * U1 / z
    zm = float(z.abs_upper())
    N = _U_N
    r = _poly_even(_UD2C, z * z)
    return r + rball(1.5 * 2 * N * (2 * N - 1) * zm ** (2 * N - 2) / (2 * N + 1))


def sincA(x):
    v = val(x)
    return lift(x, arb.sinc(v), v * D1(v), D2(v))


def sinA(x):
    v = val(x)
    s = v.sin()
    return lift(x, s, v.cos(), -s)


def cosA(x):
    v = val(x)
    c = v.cos()
    return lift(x, c, -v.sin(), -c)


def sqrtA(x):
    v = val(x)
    r = v.sqrt()
    return lift(x, r, 1 / (2 * r), -1 / (4 * v * r))


def atanA(x):
    v = val(x)
    w = 1 + v * v
    return lift(x, v.atan(), 1 / w, -2 * v / (w * w))


_UC2 = [arb((-1) ** k) / (2 * k + 1) for k in range(_U_N)]
_UDC2 = [arb((-1) ** k * 2 * k) / (2 * k + 1) for k in range(1, _U_N)]


def U_s(z):
    """U(z) = atan(z)/z: series when |z| <= 0.3 (no dependency blow-up for balls), closed form beyond"""
    zm = float(z.abs_upper())
    if zm <= 0.3:
        return _poly_even(_UC2, z * z) + rball(zm ** (2 * _U_N) / (2 * _U_N + 1) / (1 - zm * zm))
    return U_v(z)


def UD_s(z):
    zm = float(z.abs_upper())
    if zm <= 0.3:
        return _poly_even(_UDC2, z * z) + rball(2 * _U_N * zm ** (2 * _U_N - 2) / (1 - zm * zm))
    return UD_v(z)


def UA(z):
    v = val(z)
    return lift(z, U_s(v), v * UD_s(v), U2_s(v))


def VA(w):
    v = val(w)
    return lift(w, V_v(v), V_v(v, 1), V_v(v, 2))


def powA(x, p):
    v = val(x)
    return lift(x, v ** p, p * v ** (p - 1), p * (p - 1) * v ** (p - 2))


def patch():
    for mod in (R, C1, sys.modules[__name__]):
        for nm, fn in dict(sincA=sincA, sinA=sinA, cosA=cosA, sqrtA=sqrtA, atanA=atanA, UA=UA, VA=VA, powA=powA).items():
            setattr(mod, nm, fn)


patch()
