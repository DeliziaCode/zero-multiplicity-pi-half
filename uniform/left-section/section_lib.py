"""Cell-integral engine of Computation 'sections' and Computation 'the 4x4 block' (Appendix B): enclosures of the left-section
cell integrals I_jk(c) = int_{cell k} R_j dt (rows j, cells k = 1..20; cell 1 = [3,4], cell k = [k^2, k^2+1]) over a u-interval,
for every tau in [0,1] and every (X,Y) in a given box, in python-flint ball arithmetic (outward rounding, 128 bits).
Class Ctx holds the scaled building blocks of the closed form (Lemma 'closed form', Appendix A); cell_rows(C, k, rows, TOL, depth) returns
the enclosures of I_jk for the requested rows by adaptive subdivision (integrate), with the layer / tail split of cell 1.
Used by section_pieces.py.
"""
import sys
from flint import arb, ctx
ctx.prec = 128
PI = arb.pi()
WC = arb(0)
SIG0 = 60                      # default layer cutoff (sigma = (theta-theta_b)/u^2); Ctx sets s.SIG0 = pi*WC/u_hi
def sq(x): return (x * x).nonnegative_part()
def sinc(x): return x.sinc()
def asinc(z):
    zu = z.abs_upper()
    if zu.upper() == 0: return arb(1)
    zl = z.lower()
    lo = zl.asin() / zl if zl > 0 else arb(1)
    return lo.union(zu.asin() / zu)
def hull(a, b): return arb(a).union(arb(b))
def fl(x): return float(x.upper())
def pm(x): return float(x.rad())

class Ctx:
    def __init__(s, u, tau, xp, yp, nodes=20):
        s.u, s.tau, s.xp, s.yp = u, tau, xp, yp
        s.X0 = PI * PI / 2
        s.Y0 = s.X0 * (PI * (arb(3).sqrt() - 1) / 2).tan()
        s.X = s.X0 + u * xp; s.Y = s.Y0 + u * yp
        s.r = 1 + s.X * u * u
        q = sinc(PI * u / 2)
        s.nu2 = 4 / (PI * PI * q * q) + tau * u * u
        s.a2 = s.nu2 * PI * PI / 4
        s.va = s.vt(1); s.vb = s.vt(3)
        s.Yu = s.Y * u / PI
        s.cst = PI * s.nu2 / 2
        s.a_b = (s.Y * sinc(u * u * s.Y) / (s.X + u * u * sq(s.Y) * sinc(u * u * s.Y / 2) ** 2 / 2)).atan()
        s.invpb = s.invp(2 * s.vb + s.Yu)
        s.SIG0 = max(60, int(float((PI * WC / u.upper()).upper())))
        s.find_nodes(nodes)
    # --- exact scaled building blocks
    def vt(s, t0):                       # vartheta at t = t0 (exact in t0)
        g = (arb(t0) / s.nu2).sqrt()
        return 2 / PI * g * asinc(s.u * g)
    def H(s, v1, v2):                    # (t(v1)-t(v2)) / (v1-v2)
        u = s.u
        return s.a2 * (v1 + v2) * sinc(PI * u * (v1 + v2) / 2) * sinc(PI * u * (v1 - v2) / 2)
    def sv(s, v): return PI * v * sinc(PI * s.u * v)          # sin(theta)/u
    def em(s, w):                        # e(w) = (eps^2 + r psi^2 sinc^2(psi/2))/u^2, psi = pi u w
        u = s.u
        return PI * PI * s.r * sq(w) * sinc(PI * u * w / 2) ** 2 + s.X * s.X * u * u
    def aA(s, w):                        # A'(psi), psi = pi u w, w bounded away from 0
        u = s.u; S = sinc(PI * u * w / 2) ** 2
        return (s.X - s.r * PI * PI * sq(w) * S / 2) / (s.X * s.X * u * u + s.r * PI * PI * sq(w) * S)
    def invp(s, w):                      # 1/p, psi = pi u w, w > 0
        u = s.u
        return u * (s.X + PI * PI * sq(w) * sinc(PI * u * w / 2) ** 2 / 2) / (PI * w * sinc(PI * u * w))
    def wm(s, v): return v - s.vb - s.Yu
    def wp(s, v): return v + s.vb + s.Yu
    def Psi(s, v):                       # 2Phi - 2pi, bulk (w- > 0)
        return PI * (1 + s.u) * v - 2 * s.invp(s.wm(v)).atan() - 2 * s.invp(s.wp(v)).atan()
    def Fdv(s, v):                       # d(2Phi)/d vartheta, bulk
        return PI * (1 + s.u) * (1) + 2 * PI * s.u * (s.aA(s.wm(v)) + s.aA(s.wp(v)))
    # layer (sigma) blocks
    def pL(s, z):
        u2 = s.u * s.u
        return z * sinc(u2 * z) / (s.X + u2 * sq(z) * sinc(u2 * z / 2) ** 2 / 2)
    def dm(s, z): return s.X * s.X + s.r * sq(z) * sinc(s.u * s.u * z / 2) ** 2
    def alpha(s, z):
        u2 = s.u * s.u
        return (s.X - s.r * u2 * sq(z) * sinc(u2 * z / 2) ** 2 / 2) / s.dm(z)
    def vs(s, sg): return s.vb + s.u * sg / PI
    def Fb(s, sg):                       # 2Phi - 2Phi(theta_b), layer
        u = s.u; v = s.vs(sg)
        return (u * (1 + u) * sg + 2 * (s.pL(sg - s.Y).atan() - s.pL(-s.Y).atan())
                - 2 * (s.invp(s.wp(v)).atan() - s.invpb.atan()))
    def Fds(s, sg):                      # d(2Phi)/d sigma, layer
        u = s.u; v = s.vs(sg)
        return u * (1 + u) + 2 * s.alpha(sg - s.Y) + 2 * u * u * s.aA(s.wp(v))
    # --- nodes
    @staticmethod
    def bracket(G, lo, hi):
        # G increasing in the point argument (ball-valued in params). returns ball enclosing {x: G(x) contains 0 / sign change}
        assert G(lo).upper() < 0 and G(hi).lower() > 0
        a, b = lo, hi            # a: largest known point with G.upper<0
        for _ in range(70):
            m = (a + b) / 2
            if G(m).upper() < 0: a = m
            else: b = m
        xl = a
        a, b = lo, hi
        for _ in range(70):
            m = (a + b) / 2
            if G(m).lower() > 0: b = m
            else: a = m
        xr = b
        assert xl.upper() <= xr.lower() + 1e-12
        return hull(xl, xr)
    def find_nodes(s, nn):
        s.sg1 = s.bracket(lambda x: s.Fb(x) - PI, arb(8), arb(20))
        s.vn = {1: s.vb + s.u * s.sg1 / PI}
        for j in range(2, nn + 1):
            s.vn[j] = s.bracket(lambda x: s.Psi(x) - j * PI, arb(j) - arb('0.3'), arb(j) + arb('0.7'))
        s.Pt = {1: s.Pt1()}
        for j in range(2, nn + 1): s.Pt[j] = s.Ptj(j)
        s.nn = nn
    def Pt1(s, sg=None):
        u = s.u; sg = s.sg1 if sg is None else sg; v = s.vb + u * sg / PI; z = sg - s.Y
        vm = s.vb + u * sg / (2 * PI)
        K3 = s.nu2 / 2 * s.sv(vm) * sinc(u * u * sg / 2)
        g1 = sg * K3
        wp1 = s.wp(v)
        phi = s.alpha(z) + u * (1 + u) / 2 + u * u * s.aA(wp1)
        d1 = s.dm(z) * s.em(wp1)
        x1m1 = (v - s.va) * s.H(v, s.va)
        return s.nu2 * s.sv(v) ** 2 * x1m1 * g1 / (4 * phi * d1)
    def Ptj(s, j, v=None):
        u = s.u; v = s.vn[j] if v is None else v
        wm_, wp_ = s.wm(v), s.wp(v)
        phi = (1 + u) + 2 * u * (s.aA(wm_) + s.aA(wp_))
        x1 = (v - s.va) * s.H(v, s.va); x3 = (v - s.vb) * s.H(v, s.vb)
        return s.nu2 * s.sv(v) ** 2 * x1 * x3 / (2 * phi * s.em(wm_) * s.em(wp_))
    # --- node specs: list of (j, N(vartheta ball), Pt, sg(sigma ball or None)); several entries per row = node sub-balls
    def spec(s, rows):                   # list of (j, N(vartheta ball), Pt, sg(sigma ball or None)) for the wanted rows
        out = []
        for j in rows:
            if j == 1: out.append((1, s.vb + s.u * s.sg1 / PI, s.Pt[1], s.sg1))
            else: out.append((j, s.vn[j], s.Pt[j], None))
        return out
    def comb(s, vals, spec): return vals
    # --- near-node test
    @staticmethod
    def near(P, N, A=0.0):
        lo = min(float(P.lower()), float(N.lower())); hi = max(float(P.upper()), float(N.upper()))
        wP = float(P.upper()) - float(P.lower()); wN = float(N.upper()) - float(N.lower())
        return (hi - lo) <= max(A, 8 * wP + 3 * wN)
    def nearb(s, P, N, A=0.0):           # bulk-type test: no layer inside the hull
        return Ctx.near(P, N, A) and float(min(P.lower(), N.lower()) - s.vb) >= 0.12
    def sgn(s, j): return 1 if j % 2 == 0 else -1
    # --- piece evaluators: return list over spec entries of balls = integral over piece of R_j dt
    def bulk(s, k, vlo, vhi, s1, s2, spec):
        S = hull(s1, s2); v = vlo + S * (vhi - vlo)
        wm_, wp_ = s.wm(v), s.wp(v)
        base = s.cst * s.em(wm_) * s.em(wp_) / ((v - s.va) * s.H(v, s.va) * (v - s.vb) * s.H(v, s.vb))
        sn = (s.Psi(v)).sin()
        meas = (vhi - vlo) * (arb(s2) - arb(s1))
        out = []
        for (j, N, Pt, _) in spec:
            if s.nearb(v, N):
                hl = v.union(N); m = s.Fdv(hl)
                F = (v - N) * m
                val = Pt * base * sinc(F) * m / s.H(v, N)
            else:
                val = s.sgn(j) * Pt * base * sn / ((v - N) * s.H(v, N))
            out.append(val * meas)
        return out
    def layer(s, a, b, spec):             # sigma in [a,b], exact numbers
        sg = hull(a, b); u = s.u
        v = s.vs(sg); z = sg - s.Y
        core = s.dm(z) * s.em(s.wp(v)) / ((v - s.va) * s.H(v, s.va) * s.H(v, s.vb))
        if a == 0:
            m = s.Fds(hull(0, b)); S0 = sinc(sg * m) * m
        else:
            S0 = s.Fb(sg).sin() / sg
        out = []
        for (j, N, Pt, n1) in spec:
            if j == 1:
                if s.near(sg, n1):
                    hl = sg.union(n1); m = s.Fds(hl)
                    F = (sg - n1) * m
                    q = -sinc(F) * m / sg     # sin2Phi/(sigma (sigma-sg1)), j=1 -> sin2Phi = -sin F1
                else:
                    q = S0 / (sg - n1)
                val = -s.cst * Pt * core * PI * u * q / s.H(v, N)
            else:
                val = s.sgn(j) * s.cst * Pt * core * u * u * S0 / ((v - N) * s.H(v, N))
            out.append(val * (arb(b) - arb(a)))
        return out
    def tail(s, s1, s2, spec):            # cell 1, sigma>=SIG0 ; w_t = w_a + s (w_4 - w_a)
        u = s.u
        wa = u * s.SIG0 / PI; w4 = s.vt(4) - s.vb
        S = hull(s1, s2); wt = wa + S * (w4 - wa)
        qmax = PI / s.SIG0
        qb = hull(0, 0.0) .union(qmax)
        if wt.lower() > 0:
            qb = qb.intersection(u / wt) if (u / wt).is_finite() else qb
        v = s.vb + wt
        fq = 1 - qb * s.Y / PI
        wm_ = wt * fq; wp_ = s.wp(v)
        Em = PI * PI * s.r * sq(fq) * sinc(PI * u * wm_ / 2) ** 2 + s.X * s.X * qb * qb
        ep = s.em(wp_)
        invpm = qb / fq * (s.X + PI * PI * sq(wm_) * sinc(PI * u * wm_ / 2) ** 2 / 2) / (PI * sinc(PI * u * wm_))
        invpp = s.invp(wp_)
        Fb = PI * (1 + u) * wt + PI - 2 * invpm.atan() + 2 * s.a_b - 2 * invpp.atan() + 2 * s.invpb.atan()
        sn = Fb.sin()
        t1 = (v - s.va) * s.H(v, s.va); Hb = s.H(v, s.vb)
        meas = (w4 - wa) * (arb(s2) - arb(s1))
        out = []
        for (j, N, Pt, sg1) in spec:
            if j == 1:
                f1 = 1 - qb * sg1 / PI
                val = -s.cst * Pt * Em * ep / (t1 * Hb * s.H(v, N) * f1) * sn
            else:
                if s.nearb(v, N):
                    hl = v.union(N); m = s.Fdv(hl); F = (v - N) * m
                    qq = sinc(F) * m / s.H(v, N)              # sign (-1)^j already cancelled
                    val = s.cst * Pt * wt * Em * ep / (t1 * Hb) * qq
                else:
                    val = s.sgn(j) * s.cst * Pt * wt * Em * ep / (t1 * Hb) * sn / ((v - N) * s.H(v, N))
            out.append(val * meas)
        return out

def integrate(f, a0, b0, M0, TOL, depth=14, m0=8, rho=0.01, edges=None):
    """adaptive sum of f(a,b) (list of balls) over [a0,b0]; a piece is split while some row's width exceeds
    max(TOL, rho*Mj)*len/total, Mj = sum of |mid| of the initial pieces (rho = tolerated relative width)."""
    from fractions import Fraction
    tot = Fraction(b0) - Fraction(a0)
    cv = lambda a, b: f(arb(a.numerator) / a.denominator, arb(b.numerator) / b.denominator)
    init = []
    if edges is None: edges = [Fraction(a0) + tot * i / m0 for i in range(m0 + 1)]
    for a, b in zip(edges[:-1], edges[1:]):
        init.append((a, b, 0, cv(a, b)))
    nn = len(init[0][3])
    M = [sum(abs(float(p[3][j].mid())) for p in init) for j in range(nn)]
    stack = init[::-1]; res = None; npc = 0
    while stack:
        a, b, d, val = stack.pop()
        if d < depth:
            frac = float((b - a) / tot)
            if any((not x.is_finite()) or 2 * pm(x) > max(TOL, rho * M[j]) * frac for j, x in enumerate(val)):
                mid = (a + b) / 2
                stack.append((mid, b, d + 1, cv(mid, b))); stack.append((a, mid, d + 1, cv(a, mid))); continue
        if not all(x.is_finite() for x in val): raise RuntimeError('nonfinite at %s' % ((float(a), float(b)),))
        npc += 1
        res = val if res is None else [x + y for x, y in zip(res, val)]
    return res, npc

def layer_total(C, TOL, depth, spec, rho):
    from fractions import Fraction
    ed = [Fraction(0), Fraction(1, 2)]; x = 0.5
    while x < C.SIG0:
        x = min(x * 1.06, C.SIG0); ed.append(Fraction(x).limit_denominator(10 ** 4) if x < C.SIG0 else Fraction(C.SIG0))
    return integrate(lambda a, b: C.layer(a, b, spec), 0, C.SIG0, None, TOL, depth, edges=ed, rho=rho)

def tail_total(C, TOL, depth, spec, rho):
    return integrate(lambda a, b: C.tail(a, b, spec), 0, 1, None, TOL, depth, m0=16, rho=rho)

def cell_rows(C, k, rows, TOL=3e-4, depth=9, rho=0.01):
    """returns ({j: ball I_jk}, pieces) for the requested rows j"""
    spec = C.spec(rows)
    if k == 1:
        lv, n1 = layer_total(C, TOL, depth, spec, rho); tv, n2 = tail_total(C, TOL, depth, spec, rho)
        res, n = [x + y for x, y in zip(lv, tv)], n1 + n2
    else:
        vlo = C.vt(k * k); vhi = C.vt(k * k + 1)
        res, n = integrate(lambda s1, s2: C.bulk(k, vlo, vhi, s1, s2, spec), 0, 1, None, TOL, depth, m0=16, rho=rho)
    return dict(zip(rows, res)), n
