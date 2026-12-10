#!/usr/bin/env python3
"""Ball-arithmetic model of the scaled system of Lemma 'the scaled system' (Appendix A).

Provides, in python-flint ball arithmetic at 200 bits, the unknown vector V = (X, Y, Z, xi_2, ..., xi_K) of the
member, the equations G1, G2, E3, E_k (forward-mode automatic differentiation, class AD), the interval Krawczyk
operator and the 'tail' mode used by Computation 'the member box' (Appendix A): for u = 1/(c+2) in (0, u0] and
tau in [0,1], V = V0 + u v with V0 the limit; Krawczyk for G(V0 + u v, u)/u gives an enclosure of v, and every derived
quantity Q is enclosed as Q0 + u R with R a ball.
Library module (no command line); used by the scripts that import it.
"""
import sys, os, math, time
from flint import arb, arb_mat, ctx, fmpq

ctx.prec = 200
PI = arb.pi()
SQ3 = arb(3).sqrt()
NV = 0  # number of tangent components (set by setup)


def zero():
    return arb(0)


def rball(r):
    return arb("0 +/- %.8e" % (float(r) * 1.00001 + 1e-300))


class AD:
    __slots__ = ("v", "g")

    def __init__(s, v, g=None):
        s.v = v if isinstance(v, arb) else arb(v)
        s.g = g if g is not None else [arb(0)] * NV

    def _c(o):
        return o if isinstance(o, AD) else AD(o)

    def __add__(s, o):
        o = AD._c(o)
        return AD(s.v + o.v, [a + b for a, b in zip(s.g, o.g)])

    __radd__ = __add__

    def __sub__(s, o):
        o = AD._c(o)
        return AD(s.v - o.v, [a - b for a, b in zip(s.g, o.g)])

    def __rsub__(s, o):
        return AD._c(o) - s

    def __neg__(s):
        return AD(-s.v, [-a for a in s.g])

    def __mul__(s, o):
        o = AD._c(o)
        return AD(s.v * o.v, [s.v * b + o.v * a for a, b in zip(s.g, o.g)])

    __rmul__ = __mul__

    def __truediv__(s, o):
        o = AD._c(o)
        inv = 1 / o.v
        q = s.v * inv
        return AD(q, [(a - q * b) * inv for a, b in zip(s.g, o.g)])

    def __rtruediv__(s, o):
        return AD._c(o) / s


def unary(x, fv, fd):
    return AD(fv, [fd * a for a in x.g])


# ---------------- elementary functions with rigorous value and derivative enclosures ----------------
def _poly_even(coefs, x2):
    r = arb(0)
    for c in reversed(coefs):
        r = r * x2 + c
    return r


def sinc_v(x):
    return arb.sinc(x)


_D1_N = 18
_D1C = [arb((-1) ** k * 2 * k) / arb.fac_ui(2 * k + 1) for k in range(1, _D1_N)]  # coefficient of x^{2k-2}, k = 1..N-1


def D1(x):
    """sinc'(x)/x = sum_{k>=1} (-1)^k 2k x^{2k-2}/(2k+1)!"""
    xm = float(x.abs_upper())
    assert xm <= 4.0, xm
    x2 = x * x
    r = _poly_even(_D1C, x2)
    N = _D1_N
    rem = 2.0 * 2 * N * xm ** (2 * N - 2) / math.factorial(2 * N + 1)
    return r + rball(rem)


def sincA(x):
    return unary(x, sinc_v(x.v), x.v * D1(x.v))


def cosA(x):
    return unary(x, x.v.cos(), -x.v.sin())


def atanA(x):
    return unary(x, x.v.atan(), 1 / (1 + x.v * x.v))


_U_N = 14
_UC = [arb((-1) ** k) / (2 * k + 1) for k in range(_U_N)]
_UDC = [arb((-1) ** k * 2 * k) / (2 * k + 1) for k in range(1, _U_N)]


def U_v(z):
    """atan(z)/z for z >= 0 ball"""
    if z.lower() > 0:
        return z.atan() / z
    zm = float(z.abs_upper())
    assert zm <= 0.3, zm
    r = _poly_even(_UC, z * z)
    return r + rball(zm ** (2 * _U_N) / (2 * _U_N + 1) / (1 - zm * zm))


def UD_v(z):
    """U'(z)/z, U(z) = atan(z)/z"""
    if z.lower() > 0:
        U = z.atan() / z
        return (1 / (1 + z * z) - U) / (z * z)
    zm = float(z.abs_upper())
    assert zm <= 0.3, zm
    r = _poly_even(_UDC, z * z)
    return r + rball(2 * _U_N * zm ** (2 * _U_N - 2) / (1 - zm * zm))


def UA(z):
    return unary(z, U_v(z.v), z.v * UD_v(z.v))


_V_N = 24
_VC = [arb.bin_uiui(2 * k, k) / (arb(4) ** k * (2 * k + 1)) for k in range(_V_N)]  # V(w) = sum c_k w^k = asin(sqrt w)/sqrt w


def V_v(w, d=0):
    wm = float(w.abs_upper())
    assert wm <= 0.2, wm
    N = _V_N
    if d == 0:
        r = arb(0)
        for k in range(N - 1, -1, -1):
            r = r * w + _VC[k]
        return r + rball(wm ** N / (1 - wm))
    if d == 1:
        r = arb(0)
        for k in range(N - 1, 0, -1):
            r = r * w + _VC[k] * k
        return r + rball(N * wm ** (N - 1) / (1 - wm) ** 2)
    if d == 2:
        r = arb(0)
        for k in range(N - 1, 1, -1):
            r = r * w + _VC[k] * (k * (k - 1))
        return r + rball(4 * N * N * wm ** (N - 2) / (1 - wm) ** 3)
    raise ValueError


def VA(w):
    return unary(w, V_v(w.v), V_v(w.v, 1))


def VpA(w):  # V'
    return unary(w, V_v(w.v, 1), V_v(w.v, 2))


def powA(x, p):
    return unary(x, x.v ** p, p * x.v ** (p - 1))


# ---------------- the model ----------------
class Model:
    def __init__(self, K):
        self.K = K
        self.ks = list(range(2, K + 1))
        self.m = 3 + len(self.ks)  # variables X, Y, Z, xi_k
        self.NV = self.m + 1  # + u
        global NV
        NV = self.NV

    # AD constructors
    def var(self, i, v):
        g = [arb(0)] * self.NV
        g[i] = arb(1)
        return AD(arb(v) if not isinstance(v, arb) else v, g)

    def common(self, u, tau):
        q = u * (PI / 2)
        sq = sincA(q)
        sig2 = (q * sq) * (q * sq)
        rho = powA(1 + tau * sig2, arb(-1) / 2)
        Vs = VA(sig2)
        b = SQ3 * rho * VA(3 * sig2 * rho * rho) / Vs
        # f = (a-1)/u = -tau (sigma^2/u) M / V(sigma^2),  M = hull over tau' in [0,1] of (rho'^3/2)(V + 2 z' V')(z'), z' = sigma^2 rho'^2
        tp = AD(arb("0.5 +/- 0.5"))
        rho_p = powA(1 + tp * sig2, arb(-1) / 2)
        z = sig2 * rho_p * rho_p
        M = rho_p * rho_p * rho_p * (VA(z) + 2 * z * VpA(z)) * arb("0.5")
        f = -(tau * (u * (PI * PI / 4) * sq * sq) * M / Vs)
        a = 1 + u * f
        if getattr(self, 'exact_a', False):   # point test only: a = rho V(sigma^2 rho^2)/V(sigma^2)
            a = rho * VA(sig2 * rho * rho) / Vs
            f = (a - 1) / u
        nu2 = 4 / (PI * PI * sq * sq) + tau * u * u
        return dict(q=q, b=b, f=f, a=a, nu2=nu2)

    def H(self, X, p, u):
        t = PI * p * u
        return X / (PI * p * sincA(t)) + (PI * p / 2) * sincA(t / 2) / cosA(t / 2)

    def term(self, X, p, u):
        h = self.H(X, p, u)
        return h * UA(u * h)

    def Kf(self, X, Y, u):
        psi = Y * u * u
        sc = sincA(psi)
        sh = sincA(psi / 2)
        return Y * sc / (X + (Y * Y * u * u / 2) * sh * sh)

    def equations(self, V, u, tau, extra=False):
        """V = list of AD (X, Y, Z, xi_k...), u AD, tau arb; returns list of AD [G1, G2, E3, E_k...] (+ info dict)"""
        X, Y, Z = V[0], V[1], V[2]
        xis = V[3:]
        C = self.common(u, tau)
        b, f, a = C["b"], C["f"], C["a"]
        e = b + Y * u / PI
        G1 = (PI / 2) * f + (PI / 2) * a + self.term(X, e - a, u) - self.term(X, e + a, u)
        G2 = (PI / 2) * b * (1 + u) - atanA(self.Kf(X, Y, u)) + PI / 2 - u * self.term(X, b + e, u) - PI
        th3 = b + (Y + Z) * u / PI
        E3 = (PI / 2) * (1 + u) * th3 + atanA(self.Kf(X, Z, u)) + PI / 2 - u * self.term(X, th3 + e, u) - 3 * PI / 2
        eqs = [G1, G2, E3]
        for k, xi in zip(self.ks, xis):
            th = k + xi * u
            eqs.append((PI / 2) * (xi * (1 + u) + k) - self.term(X, th - e, u) - self.term(X, th + e, u))
        info = dict(C=C, e=e, th3=th3)
        return eqs, info

    def quantities(self, V, u, tau):
        """dict of derived AD quantities: epsc2, etac, wc, W12, Fk (=(x_k-k^2)/u) per k"""
        X, Y, Z = V[0], V[1], V[2]
        xis = V[3:]
        C = self.common(u, tau)
        b, nu2 = C["b"], C["nu2"]
        e = b + Y * u / PI
        r = 1 + X * u * u
        out = {}
        out["epsc2"] = X * (1 - 2 * u) * (1 - 2 * u)
        out["etac"] = (PI * b + Y * u) * (1 - 2 * u)
        # sliver
        YZ = Y + Z
        arg1 = u * (PI * b + YZ * u / 2)
        wt = nu2 * (PI * b + YZ * u / 2) * (YZ / 2) * sincA(arg1) * sincA(YZ * u * u / 2)  # w / u
        out["wc"] = wt * (1 - 2 * u)
        th3 = b + YZ * u / PI
        pp = th3 + e
        sc_pp = sincA(PI * pp * u / 2)
        sc_Z = sincA(Z * u * u / 2)
        A3 = X * X + r * Z * Z * sc_Z * sc_Z
        B3 = r * PI * PI * pp * pp * sc_pp * sc_pp + X * X * u * u
        p3 = A3 * B3 / (r * r * r * r)
        fm = (X - r * Z * Z * u * u * sc_Z * sc_Z / 2) / A3
        fp = (X - r * PI * PI * pp * pp * sc_pp * sc_pp / 2) / B3
        phi3 = u * (1 + u) / 2 + fm + u * u * fp
        x1 = 3 + u * wt
        n1 = nu2 - u * u * x1
        den1 = x1 * n1 * (x1 - 1) * wt  # W1 = u^5 p3 phi3 / den1

        def fbulk(p):
            sc = sincA(PI * p * u / 2)
            Bq = r * PI * PI * p * p * sc * sc + X * X * u * u
            return Bq, (X - r * PI * PI * p * p * sc * sc / 2) / Bq

        def xk(th):
            sc = sincA(PI * th * u / 2)
            return nu2 * PI * PI * th * th * sc * sc / 4

        for k, xi in zip(self.ks, xis):
            th = k + xi * u
            out["F%d" % k] = (xk(th) - k * k)  # to be divided by u by the caller (mean value) -- stored as raw x_k - k^2
            out["x%d" % k] = xk(th)
        # W2 (k = 2)
        th = 2 + xis[0] * u
        Bm, fm2 = fbulk(th - e)
        Bp, fp2 = fbulk(th + e)
        p4 = Bm * Bp / (r * r * r * r)
        phi4 = (1 + u) / 2 + u * (fm2 + fp2)
        x2 = xk(th)
        n2 = nu2 - u * u * x2
        den2 = x2 * n2 * (x2 - 1) * (x2 - 3)
        out["W12"] = (p3 * phi3 / den1) / (p4 * phi4 / den2)
        return out


# ---------------- Krawczyk drivers ----------------
def mid(x):
    return x.mid()


def hull(a, b):
    return a.union(b)


def mat_from_AD(eqs, m):
    return arb_mat(m, m, [eqs[i].g[j] for i in range(m) for j in range(m)])


def midmat(J):
    n, mm = J.nrows(), J.ncols()
    return arb_mat(n, mm, [J[i, j].mid() for i in range(n) for j in range(mm)])


def inside(Kv, B):
    """Kv strictly inside the interior of ball B"""
    return Kv.lower() > B.lower() and Kv.upper() < B.upper()


def ball_mr(m, r):
    return arb(m).union(arb(m)) if r == 0 else arb(m) + arb("0 +/- %.8e" % (float(r) * 1.00001 + 1e-300))


def make_box(Vc, rad):
    return [Vc[i] + rball(rad[i]) for i in range(len(Vc))]


def krawczyk_piece(M, Vc, uint, tau, C=None, rad0=None, maxit=40, verbose=False):
    """Vc: list of exact arb centres; uint: arb ball for u; tau: arb ball for tau.  Returns (ok, box)."""
    m = M.m
    Vad = [AD(v) for v in Vc]
    G, _ = M.equations(Vad, AD(uint), tau)
    Gc = arb_mat(m, 1, [G[i].v for i in range(m)])
    if C is None:
        # midpoint Jacobian at the centre, u = mid, tau = mid
        Vm = [M.var(i, Vc[i]) for i in range(m)]
        Gm, _ = M.equations(Vm, AD(uint.mid()), tau.mid())
        J0 = midmat(mat_from_AD(Gm, m))
        C = midmat(J0.inv())
    CG = C * Gc
    rad = rad0 or [float(abs(CG[i, 0]).abs_upper()) * 2 + 1e-40 for i in range(m)]
    for it in range(maxit):
        B = make_box(Vc, rad)
        Vb = [M.var(i, B[i]) for i in range(m)]
        try:
            eqs, _ = M.equations(Vb, AD(uint), tau)
        except AssertionError:
            return False, None, C
        J = mat_from_AD(eqs, m)
        I = arb_mat(m, m, [1 if i == j else 0 for i in range(m) for j in range(m)])
        T = I - C * J
        d = arb_mat(m, 1, [B[i] - Vc[i] for i in range(m)])
        Kv = [Vc[i] - CG[i, 0] + (T * d)[i, 0] for i in range(m)]
        if all(inside(Kv[i], B[i]) for i in range(m)):
            return True, Kv, C
        newrad = [max(float(abs(Kv[i] - Vc[i]).abs_upper()) * 1.3, rad[i] * 1.0) for i in range(m)]
        rad = [max(newrad[i], rad[i] * 1.5) if not inside(Kv[i], B[i]) else rad[i] for i in range(m)]
        if verbose:
            print("   it", it, "rad", ["%.2e" % r for r in rad], flush=True)
        if max(rad) > 1e3:
            break
    return False, None, C


def refine_piece(M, Kv, Vc, uint, tau, C, rounds=3):
    m = M.m
    B = Kv
    for _ in range(rounds):
        Vb = [M.var(i, B[i]) for i in range(m)]
        eqs, _ = M.equations(Vb, AD(uint), tau)
        J = mat_from_AD(eqs, m)
        c = [b.mid() for b in B]
        Vcc = [AD(x) for x in c]
        G, _ = M.equations(Vcc, AD(uint), tau)
        Gc = arb_mat(m, 1, [G[i].v for i in range(m)])
        I = arb_mat(m, m, [1 if i == j else 0 for i in range(m) for j in range(m)])
        T = I - C * J
        d = arb_mat(m, 1, [B[i] - c[i] for i in range(m)])
        K2 = [c[i] - (C * Gc)[i, 0] + (T * d)[i, 0] for i in range(m)]
        B = [B[i].intersection(K2[i]) if B[i].overlaps(K2[i]) else B[i] for i in range(m)]
    return B


def limitV(M):
    X0 = PI * PI / 2
    Y0 = X0 * ((PI * (SQ3 - 1) / 2).tan())
    Z0 = X0 * ((PI * (1 - SQ3 / 2)).tan())
    return [X0, Y0, Z0] + [arb(k) * (k * k - 1) / (k * k - 3) for k in M.ks]


def newton_center(M, u, tau, V0=None, iters=30):
    """float-ish Newton (mids) at the point u (arb), tau (arb point); returns list of exact arb mids"""
    m = M.m
    V = [x.mid() for x in (V0 or limitV(M))]
    for it in range(iters):
        Vad = [M.var(i, V[i]) for i in range(m)]
        eqs, _ = M.equations(Vad, AD(u), tau)
        J = mat_from_AD(eqs, m)
        Gv = arb_mat(m, 1, [eqs[i].v for i in range(m)])
        d = J.solve(Gv)
        V = [(V[i] - d[i, 0]).mid() for i in range(m)]
        if max(float(abs(d[i, 0]).abs_upper()) for i in range(m)) < 1e-30:
            break
    return V


def tail(M, u0, tau=None, verbose=False):
    """Rescaled Krawczyk: u in [0,u0], V = V0 + u v.  Returns (ok, vbox, info dict of explicit remainders)."""
    m = M.m
    tau = tau or arb("0.5 +/- 0.5")
    V0 = limitV(M)
    U = arb("%.17g" % u0) if False else arb(u0)
    uint = arb(0).union(U)

    def evalbox(vbox):
        Vb = [M.var(i, V0[i] + uint * vbox[i]) for i in range(m)]
        uu = M.var(m, uint)
        eqs, info = M.equations(Vb, uu, tau)
        J = mat_from_AD(eqs, m)
        gu = arb_mat(m, 1, [eqs[i].g[m] for i in range(m)])
        return J, gu

    # centre by linearisation at the base point (u = 0): v* = -J0^{-1} gu0, with tau = 1/2 point
    Vb = [M.var(i, V0[i]) for i in range(m)]
    eqs, info = M.equations(Vb, M.var(m, arb(0)), tau.mid())
    J0 = midmat(mat_from_AD(eqs, m))
    gu0 = arb_mat(m, 1, [eqs[i].g[m].mid() for i in range(m)])
    C = midmat(J0.inv())
    vc = [(-(C * gu0)[i, 0]).mid() for i in range(m)]
    rad = [0.05 * float(abs(vc[i]).abs_upper()) + 0.05 for i in range(m)]
    cap = [4 * float(abs(vc[i]).abs_upper()) + 10 for i in range(m)]
    for it in range(60):
        vbox = [vc[i] + rball(rad[i]) for i in range(m)]
        try:
            J, gu = evalbox(vbox)
        except AssertionError:
            if verbose:
                print("  tail it", it, "assertion (box too large)", flush=True)
            return False, None, None
        Gt = J * arb_mat(m, 1, vc) + gu
        I = arb_mat(m, m, [1 if i == j else 0 for i in range(m) for j in range(m)])
        T = I - C * J
        d = arb_mat(m, 1, [vbox[i] - vc[i] for i in range(m)])
        CG = C * Gt
        Kv = [vc[i] - CG[i, 0] + (T * d)[i, 0] for i in range(m)]
        ok = all(inside(Kv[i], vbox[i]) for i in range(m))
        if verbose:
            print("  tail it", it, ok, ["%.3e" % r for r in rad], flush=True)
        if ok:
            break
        rad = [min(cap[i], max(float(abs(Kv[i] - vc[i]).abs_upper()) * 1.2, rad[i] * 1.2)) for i in range(m)]
        if it > 8 and all(rad[i] >= cap[i] for i in range(m)):
            return False, None, None
    # refine
    vb = Kv
    for _ in range(6):
        J, gu = evalbox(vb)
        c2 = [x.mid() for x in vb]
        Gt = J * arb_mat(m, 1, c2) + gu
        T = I - C * J
        d = arb_mat(m, 1, [vb[i] - c2[i] for i in range(m)])
        CG = C * Gt
        K2 = [c2[i] - CG[i, 0] + (T * d)[i, 0] for i in range(m)]
        vb = [vb[i].intersection(K2[i]) for i in range(m)]
    return True, vb, dict(V0=V0, u0=u0, tau=tau, uint=uint)


def tail_quantities(M, vb, info):
    """explicit remainders: Q in Q0 + u*R for u in (0,u0]; returns dict name -> (Q0 ball, R ball)"""
    m = M.m
    V0, uint, tau = info["V0"], info["uint"], info["tau"]
    Vb = [M.var(i, V0[i] + uint * vb[i]) for i in range(m)]
    uu = M.var(m, uint)
    Q = M.quantities(Vb, uu, tau)
    # base values
    Vz = [AD(x) for x in V0]
    Q0 = M.quantities(Vz, AD(arb(0)), tau)
    out = {}
    for name, q in Q.items():
        R = q.g[m]
        for i in range(m):
            R = R + q.g[i] * vb[i]
        out[name] = (Q0[name].v, R, q.v)
    return out
