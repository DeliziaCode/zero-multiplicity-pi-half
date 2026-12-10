#!/usr/bin/env python3
"""certify_box.py: certify c_0(n_{c+1}) >= c by the box criterion (block version, K = 4 or K = 0) in ball arithmetic.

For each integer c in [C0, C1] the program
  1. computes n = n_{c+1} = ceil(1/sin^2(pi/(2(c+2)))) and checks that the ball 1/sin^2(...) does not straddle an integer;
  2. solves the two pin equations Phi(phi_1) = pi/2, Phi(phi_2) = pi of the pinned member (t(phi_1) = 1, t(phi_2) = 3)
     for (eps, eta) = (r - 1, eta) and proves existence and uniqueness of the solution in a ball of radius 2^-80 by a
     Krawczyk test;
  3. encloses the nodes x_k = n sin^2(phi_{k+2}/2), k = 1..c (Phi strictly increasing, bracket checked in ball
     arithmetic) and rounds them to the grid 2^-50; these dyadic numbers are the nodes y_k of the box criterion;
  4. encloses every needed cell integral of the Lagrange basis R_j on the nodes by Gauss-Legendre quadrature, with the
     remainder bounded by the classical Gauss-Legendre error term and Cauchy's estimate for the 2Q-th derivative on
     discs of radius rho around the interval (adaptive splitting);
  5. computes the residual rhat = F(xhat) at the centre xhat (the first K nodes shifted to solve rows 1..K of F = 0 to
     first order), the window entries m_jk (maximum over the cells a window meets), the block matrix N = (I + E)^{-1},
     and radii b from a floating-point solve of (I - M')b = rhat/2 (plus slack), rounded up to the grid 2^-40;
  6. checks every inequality of the box criterion, the disjointness of the windows, xhat_1 - b_1 >= 3 and
     xhat_c + b_c <= n in exact integer arithmetic on outward-rounded values.
A record with "ok": true means every hypothesis held.  Arithmetic: python-flint (Arb) balls at 128-bit precision.

Usage:  python3 certify_box.py C0 C1 OUT.jsonl [K=4|K=0] [MAXSECONDS]
Each c appends one JSON line to OUT.jsonl (sizes already present are skipped).  The record holds c, n, eps and eta
(20 digits), and under "B" the verdict "ok", the list of failed hypotheses "fails" and the margins: min_row_slack
(absolute, smallest b_i minus left side), s1 = xhat_1 - b_1 - 3, mingap (smallest gap between windows),
s2 = n - xhat_c - b_c, bmax, b1, rmax (largest bound on |rhat_j|), x1, xc, K, delta_max (largest centring shift),
rowsum (largest row sum of the window matrix) and timings.
"""
import sys, json, time, math
import numpy as np
from flint import arb, ctx, arb_mat, fmpz

ctx.prec = 128
UNIT = arb(0, 1)          # [0 +/- 1]: x*UNIT = [0 +/- |x|] encloses +/- radius
PI = arb.pi()
LOGTOL = math.log(1e-12)  # target remainder per piece (float planning only; the bound used is rigorous)
QSPLIT = 9
QMAX = 26
RHOS = np.array([0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.6, 8, 11, 16, 32, 64, 128, 512])

_GL = {}
def gl(Q):
    if Q not in _GL:
        xs, ws = [], []
        for k in range(Q):
            x, w = arb.legendre_p_root(Q, k, weight=True)
            xs.append(x); ws.append(w)
        s = sum(ws, arb(0))
        assert s.contains(2) and s.rad() < 1e-30
        _GL[Q] = (xs, ws)
    return _GL[Q]

def kappa(Q):  # (Q!)^4 / ((2Q+1) ((2Q)!)^2)
    f = arb.fac_ui(Q); g = arb.fac_ui(2 * Q)
    return f ** 4 / ((2 * Q + 1) * g ** 2)

LOGK = [0.0] + [4 * math.lgamma(Q + 1) - math.log(2 * Q + 1) - 2 * math.lgamma(2 * Q + 1) for Q in range(1, QMAX + 1)]

def exact_int(x):
    """integer value of a ball known to enclose exactly one integer at its floor"""
    f = x.floor()
    u = f.unique_fmpz()
    assert u is not None, "floor straddles an integer"
    return int(u)

def up_float(x):
    """float >= every point of the arb ball x (absolute value upper bound handled by caller)"""
    return float(np.nextafter(float(x.upper()), np.inf))

# ------------------------------------------------------------------ pins
def uprime(a, r):
    cs = a.cos()
    return (r * cs - 1) / (r * r + 1 - 2 * r * cs)

def dudr(a, r):
    return -a.sin() / (r * r + 1 - 2 * r * a.cos())

def phi(th, eps, eta, c):
    r = 1 + eps
    a = th - eta; b = th + eta
    return (c + 3) * th / 2 + (a.sin() / (r - a.cos())).atan() + (b.sin() / (r - b.cos())).atan()

def dphi(th, eps, eta, c):
    r = 1 + eps
    a = th - eta; b = th + eta
    return (c + 3) * arb(1) / 2 + uprime(a, r) + uprime(b, r)

def n_of(c):
    C = c + 1
    s = (PI / (2 * (c + 2))).sin() ** 2
    x = 1 / s
    f = x.ceil()
    u = f.unique_fmpz()
    assert u is not None
    # also assert ball does not straddle an integer: ceil(lower)==ceil(upper)
    assert x.lower().ceil().unique_fmpz() == x.upper().ceil().unique_fmpz()
    return int(u)

def pins(c, n):
    nn = arb(n)
    th1 = 2 * (arb(1) / nn).sqrt().asin()
    th3 = 2 * (arb(3) / nn).sqrt().asin()
    def F(eps, eta):
        return [phi(th1, eps, eta, c) - PI / 2, phi(th3, eps, eta, c) - PI]
    def J(eps, eta):
        r = 1 + eps
        out = []
        for th in (th1, th3):
            a = th - eta; b = th + eta
            out.append([dudr(a, r) + dudr(b, r), -uprime(a, r) + uprime(b, r)])
        return out
    eps = (PI ** 2 / (2 * c * c)); eta = PI * arb(3).sqrt() / c
    for it in range(60):
        f = F(eps, eta); j = J(eps, eta)
        det = j[0][0] * j[1][1] - j[0][1] * j[1][0]
        d0 = (j[1][1] * f[0] - j[0][1] * f[1]) / det
        d1 = (-j[1][0] * f[0] + j[0][0] * f[1]) / det
        step = 1.0
        while True:
            e2 = eps - d0 * step; h2 = eta - d1 * step
            if e2.mid() > 0: break
            step /= 2
        eps, eta = e2.mid(), h2.mid()
        if abs(float(d0)) < 1e-30 and abs(float(d1)) < 1e-30 and it > 3:
            break
    f = F(eps, eta)
    assert abs(float(f[0])) < 1e-30 and abs(float(f[1])) < 1e-30, (f,)
    # Krawczyk
    rad = arb(2) ** (-80)
    X = [arb(eps, rad), arb(eta, rad)]
    X = [arb(eps.mid(), 0) + arb(0, rad), arb(eta.mid(), 0) + arb(0, rad)]
    x0 = [eps.mid(), eta.mid()]
    j0 = J(x0[0], x0[1])
    Y = arb_mat(2, 2, [j0[0][0], j0[0][1], j0[1][0], j0[1][1]]).inv()
    fx = F(x0[0], x0[1])
    JX = J(X[0], X[1])
    JXm = arb_mat(2, 2, [JX[0][0], JX[0][1], JX[1][0], JX[1][1]])
    IYJ = arb_mat(2, 2, [1, 0, 0, 1]) - Y * JXm
    dX = arb_mat(2, 1, [X[0] - x0[0], X[1] - x0[1]])
    K = arb_mat(2, 1, [x0[0], x0[1]]) - Y * arb_mat(2, 1, [fx[0], fx[1]]) + IYJ * dX
    for i in range(2):
        Ki = K[i, 0]
        assert Ki.lower() > X[i].lower() and Ki.upper() < X[i].upper(), "Krawczyk failed"
    assert (1 + K[0, 0]).lower() > 1
    return K[0, 0], K[1, 0], th1, th3

def nodes(c, n, eps, eta):
    """certified enclosures of x_k = n sin^2(theta_k/2), Phi(theta_k)=(k+2)pi/2, k=1..c; Phi' > 0 for eps>0"""
    assert eps.lower() > 0
    X = []
    nn = arb(n)
    epsm, etam = eps.mid(), eta.mid()
    half = arb(2) ** (-90)
    ef, hf = float(epsm), float(etam)
    def phif(t):
        r = 1 + ef
        return (c + 3) * t / 2 + math.atan2(math.sin(t - hf), r - math.cos(t - hf)) + math.atan2(math.sin(t + hf), r - math.cos(t + hf))
    for k in range(1, c + 1):
        tgt = (k + 2) * PI / 2
        # float bisection for a seed (Phi increasing), then arb Newton
        tf = float(tgt); flo, fhi = 0.0, math.pi
        for _ in range(70):
            mid = (flo + fhi) / 2
            if phif(mid) > tf: fhi = mid
            else: flo = mid
        th = arb((flo + fhi) / 2)
        for it in range(12):
            f = phi(th, epsm, etam, c) - tgt
            fp = dphi(th, epsm, etam, c)
            t2 = (th - f / fp).mid()
            done = abs(float(t2 - th)) < 1e-36
            th = t2
            if done: break
        assert done, ("newton", k)
        a, b = th - half, th + half
        # monotone: Phi increasing for r>1
        assert (phi(a, eps, eta, c) - tgt).upper() < 0 and (phi(b, eps, eta, c) - tgt).lower() > 0, ("bracket", k)
        thb = arb(th, half)
        x = nn * (thb / 2).sin() ** 2
        X.append(x)
    return X

# ------------------------------------------------------------------ Lagrange machinery
class Lag:
    def __init__(self, Y):
        self.c = len(Y)
        self.Y = np.array(Y, dtype=object)
        self.Yf = np.array([float(y) for y in Y])
        c = self.c
        invW = []
        for j in range(c):
            d = self.Y[j] - self.Y
            d[j] = arb(1)
            invW.append(d.prod())
        self.W = np.array([1 / w for w in invW], dtype=object)
        self.absWup = np.array([w.abs_upper() for w in self.W], dtype=object)
        self.logW = np.array([math.log(abs(float(w))) if float(w) != 0 else -1e300 for w in self.W])
        # float log|W| may over/underflow in float(): use arb log
        self.logW = np.array([float(w.abs_upper().log()) for w in self.W])
        self.cache = {}
        self.npieces = 0
        self.npts = 0

    def plan(self, al, be):
        L = be - al; m = (al + be) / 2
        dm = np.abs(m - self.Yf)
        D = dm[None, :] + (L / 2 + RHOS[:, None])
        logD = np.log(D)
        base = logD.sum(1) + (self.logW[None, :] - logD).max(1)
        best = None
        for Q in range(1, QMAX + 1):
            lb = (2 * Q + 1) * math.log(L) + LOGK[Q] - 2 * Q * np.log(RHOS) + base
            i = int(np.argmin(lb))
            if lb[i] <= LOGTOL:
                return Q, float(RHOS[i])
        return None, None

    def direct(self, al, be, Q, rho):
        """vector (object array) of enclosures of int_al^be R_j, with GL(Q) + Cauchy-remainder radius"""
        L = be - al; m = (al + be) / 2
        xs, ws = gl(Q)
        S = np.array([arb(0)] * self.c, dtype=object)
        for p in range(Q):
            t = m + (L / 2) * xs[p]
            d = t - self.Y
            ell = d.prod()
            e = ell * ws[p] * (L / 2)
            if ell.contains(0):
                # slow safe path: direct products
                v = []
                for j in range(self.c):
                    dd = d.copy(); dd[j] = arb(1)
                    v.append(dd.prod() * ws[p] * (L / 2))
                S = S + np.array(v, dtype=object)
            else:
                S = S + e / d
        S = S * self.W
        # remainder: L^(2Q+1) kappa_Q / rho^(2Q) * sup_{|z-m|<=L/2+rho} |R_j(z)|,  sup <= |W_j| prod_{i!=j}(|m-y_i| + L/2 + rho)
        r = L / 2 + arb(rho)
        Dm = np.array([x.abs_upper() for x in (m - self.Y)], dtype=object) + r
        P = Dm.prod()
        coef = L ** (2 * Q + 1) * kappa(Q) / arb(rho) ** (2 * Q)
        bound = coef * self.absWup * P / Dm
        self.npieces += 1; self.npts += Q
        return S + bound * UNIT

    def integ(self, al, be, depth=0):
        """al, be exact arb endpoints; adaptive pieces"""
        if be == al:
            return np.array([arb(0)] * self.c, dtype=object)
        Q, rho = self.plan(float(al), float(be))
        if (Q is None or Q > QSPLIT) and depth < 40:
            m = (al + be) / 2
            return self.integ(al, m, depth + 1) + self.integ(m, be, depth + 1)
        if Q is None:
            raise RuntimeError("no plan")
        return self.direct(al, be, Q, rho)

    def cell(self, a):
        v = self.cache.get(a)
        if v is None:
            v = self.integ(arb(a), arb(a + 1))
            self.cache[a] = v
        return v

def row_float_up(vec, k):
    """float upper bounds of |vec_j - delta_jk|"""
    v = vec.copy()
    v[k] = v[k] - 1
    return np.array([up_float(x.abs_upper()) for x in v])

# ------------------------------------------------------------------ the certificate
S50 = 2 ** 50
KBLOCK = 4   # block size K of the block version of the box criterion (K = 0: plain criterion)
LAST = None

def pass_B(c, n, X, tol_slack=1e-9):
    t0 = time.time()
    # dyadic nodes y_k = X_k mid rounded to 2^-50
    Yint = []
    for x in X:
        v = (x.mid() * S50 + arb(1) / 2).floor().unique_fmpz()
        assert v is not None
        Yint.append(int(v))
    Y = [arb(v) / S50 for v in Yint]
    assert all(y.is_exact() for y in Y)
    lag = Lag(Y)
    a = [v >> 50 for v in Yint]
    assert all(a[i] < a[i + 1] for i in range(c - 1)), "two nodes share a cell"
    assert a[0] >= 3 and a[-1] <= n - 1
    sig = [1 if k % 2 == 0 else -1 for k in range(c)]   # sigma_k = (-1)^(k-1), k 1-based
    res = np.array([arb(0)] * c, dtype=object)
    m = np.zeros((c, c))
    KB = KBLOCK
    Rb4 = [None] * max(KB, 1)
    zero = arb(0)
    t1 = time.time()
    # s~ integral: pieces
    res = res + lag.integ(arb(0), arb(1))
    res = res - lag.integ(arb(1), arb(3))
    res = res + lag.integ(arb(3), arb(a[0]))
    for k in range(c - 1):
        if a[k + 1] > a[k] + 1:
            g = lag.integ(arb(a[k] + 1), arb(a[k + 1]))
            res = res + g if sig[k + 1] > 0 else res - g
    g = lag.integ(arb(a[-1] + 1), arb(n))
    res = res - g if sig[-1] > 0 else res + g
    t2 = time.time()
    for k in range(c):
        v = lag.integ(arb(a[k]), arb(a[k] + 1))
        if k < KB: lag.cache[a[k]] = v
        coef = sig[k] * (2 * (Y[k] - a[k]) - 1)
        res = res + coef * v
        m[:, k] = row_float_up(v, k)
        if k < KB:
            Rb4[k] = v[:KB].copy()
            Rb4[k] = v          # keep whole vector for k<4 (needed for the centring shift)
    t3 = time.time()
    # block centre
    if KB:
        Jm = arb_mat(KB, KB, [2 * sig[k] * Rb4[k][j] for j in range(KB) for k in range(KB)])
        rhs = arb_mat(KB, 1, [-res[j] for j in range(KB)])
        dl = Jm.solve(rhs)
    Xh = list(Yint)
    clamped = []
    for k in range(KB):
        dk = dl[k, 0]
        v = (arb(Yint[k]) / S50 + dk.mid()) * S50 + arb(1) / 2
        Xh[k] = int(v.floor().unique_fmpz())
        if (Xh[k] >> 50) != a[k]:
            clamped.append(k + 1)
            Xh[k] = min(max(Xh[k], (a[k] << 50) + 2 ** 30), ((a[k] + 1) << 50) - 2 ** 30)
    global LAST
    # residual at centre
    resh = res.copy()
    for k in range(KB):
        shift = arb(Xh[k] - Yint[k]) / S50
        resh = resh + (2 * sig[k]) * Rb4[k] * shift
    if KB:
        E4 = arb_mat(KB, KB, [Rb4[k][j] - (1 if j == k else 0) for j in range(KB) for k in range(KB)])
        N = (arb_mat(KB, KB, [1 if i == j else 0 for i in range(KB) for j in range(KB)]) + E4).inv()
        Nup = np.array([[up_float(N[i, j].abs_upper()) for j in range(KB)] for i in range(KB)])
    else:
        N = None; Nup = np.zeros((0, 0))
    LAST = dict(resh=resh, Xh=Xh, Yint=Yint, a=a, N=N)
    rup = np.array([up_float(x.abs_upper()) for x in resh])
    # float fixed point with window maxima
    def build(Mfull):
        Mp = Mfull.copy()
        g = rup / 2
        if KB:
            Mp[:KB, :] = Nup @ Mfull[:KB, :]
            Mp[:KB, :KB] = 0.0
            g[:KB] = Nup @ (rup[:KB] / 2)
        return Mp, g
    Xf = np.array([v / S50 for v in Xh], dtype=float)
    # windows: start with own cell only
    bf = np.zeros(c)
    extra = {}   # (k) -> max matrix column override
    Mfull = m.copy()
    def window_cells(b):
        lo = [((Xh[k] - int(math.ceil(b[k] * S50))) >> 50) for k in range(c)]
        hi = [((Xh[k] + int(math.ceil(b[k] * S50))) >> 50) for k in range(c)]
        return lo, hi
    for it in range(8):
        Mp, g = build(Mfull)
        IM = np.eye(c) - Mp
        b0 = np.linalg.solve(IM, g)
        w = np.linalg.solve(IM, np.ones(c))
        b = b0 + tol_slack * w
        assert b.min() > 0 and w.min() > 0
        lo, hi = window_cells(b)
        changed = False
        for k in range(c):
            cells = range(lo[k], hi[k] + 1)
            if lo[k] == hi[k] == a[k]:
                continue
            col = m[:, k].copy()
            for aa in cells:
                if aa == a[k]:
                    continue
                v = lag.cell(aa)
                col = np.maximum(col, row_float_up(v, k))
            if not np.array_equal(col, Mfull[:, k]):
                Mfull[:, k] = col; changed = True
        if not changed:
            break
    assert not changed, "windows did not stabilise"
    Mp, g = build(Mfull)
    # ---- exact check in integers
    BU = 40
    Bint = [int(math.ceil(x * 2 ** BU)) for x in b]            # b on 2^-40 grid (rounded up)
    B50 = [v << 10 for v in Bint]                              # on 2^-50 grid
    lo = [(Xh[k] - B50[k]) >> 50 for k in range(c)]
    hi = [(Xh[k] + B50[k]) >> 50 for k in range(c)]
    # windows' cells all integrated?  (Mfull columns were built from b before rounding up; re-verify cell sets)
    for k in range(c):
        if not (lo[k] == hi[k] == a[k]):
            cells = [x for x in range(lo[k], hi[k] + 1)]
            col = m[:, k].copy()
            for aa in cells:
                if aa == a[k]: continue
                col = np.maximum(col, row_float_up(lag.cell(aa), k))
            assert np.array_equal(col, Mfull[:, k]), "window cells changed after rounding"
    fails = []
    for k in range(KB):
        if not (lo[k] == hi[k] == a[k]): fails.append(("window-not-in-cell", k + 1))
    SC = 60
    assert Mfull.max() < 7 and m.max() < 7
    M60 = np.ceil(Mfull * 2.0 ** SC).astype(np.int64).astype(object)
    R60 = np.array([int(math.ceil(v * 2.0 ** SC)) for v in rup], dtype=object)
    # rows >= 5: R*2^39 + sum_k M60 B40 <= B40 * 2^60   (units 2^-100)
    Bo = np.array(Bint, dtype=object)
    slack = []
    for j in range(KB, c):
        lhs = int(R60[j]) * 2 ** 39 + int(np.dot(M60[j, :], Bo))
        rhs = Bint[j] * 2 ** 60
        if lhs > rhs: fails.append(("row", j + 1, float(lhs - rhs) / 2 ** 100))
        slack.append(float(rhs - lhs) / 2 ** 100)
    # rows <= 4 : Z_ik = sum_j N60_ij M60_jk (units 2^-120);  units 2^-160
    N60 = [[int(math.ceil(Nup[i, j] * 2.0 ** SC)) for j in range(KB)] for i in range(KB)]
    for i in range(KB):
        lhs = sum(N60[i][j] * int(R60[j]) for j in range(KB)) * 2 ** 39
        Z = [sum(N60[i][j] * int(M60[j, k]) for j in range(KB)) for k in range(KB, c)]
        lhs += int(np.dot(np.array(Z, dtype=object), Bo[KB:]))
        rhs = Bint[i] * 2 ** 120
        if lhs > rhs: fails.append(("row", i + 1, float(lhs - rhs) / 2 ** 160))
        slack.insert(i, float(rhs - lhs) / 2 ** 160)
    # geometry (units 2^-50)
    s1 = Xh[0] - B50[0] - 3 * S50
    gaps = [(Xh[k + 1] - B50[k + 1]) - (Xh[k] + B50[k]) for k in range(c - 1)]
    s2 = n * S50 - (Xh[-1] + B50[-1])
    if s1 < 0: fails.append(("x1-b1<3", s1 / S50))
    if min(gaps) <= 0: fails.append(("windows overlap", int(np.argmin(gaps)) + 1))
    if s2 < 0: fails.append(("xc+bc>n", s2 / S50))
    rel = [slack[j] / (Bint[j] / 2 ** 40) for j in range(c)]
    rs = Mp.sum(1)
    rowsum_max = float(rs.max()); rowsum_arg = int(np.argmax(rs)) + 1
    return dict(ok=not fails, fails=fails, min_row_slack=min(slack), min_row_slack_rel=min(rel),
                s1=s1 / S50, mingap=min(gaps) / S50, s2=s2 / S50, bmax=max(Bint) / 2 ** 40,
                bmin=min(Bint) / 2 ** 40, rmax=float(rup.max()), x1=Xh[0] / S50, xc=Xh[-1] / S50,
                clamped=clamped, delta_max=max([abs(Xh[k] - Yint[k]) for k in range(KB)] + [0]) / S50, K=KB,
                multi_cell_windows=sum(1 for k in range(c) if not (lo[k] == hi[k] == a[k])),
                pieces=lag.npieces, pts=lag.npts, t_resid=t2 - t1, t_cells=t3 - t2, time=time.time() - t0,
                maxrow_dyadic=None, b1=Bint[0] / 2 ** 40, b1c=c * Bint[0] / 2 ** 40,
                rowsum=rowsum_max, rowsum_arg=rowsum_arg, rhat_max_j5=float(rup[4:].max()) if c > 4 else None)

def main():
    global KBLOCK
    for a_ in list(sys.argv[1:]):
        if a_.startswith("K="):
            KBLOCK = int(a_[2:]); sys.argv.remove(a_)
    c0, c1 = int(sys.argv[1]), int(sys.argv[2]); out = sys.argv[3]
    maxsec = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
    T0 = time.time()
    done = set()
    try:
        for line in open(out):
            done.add(json.loads(line)["c"])
    except FileNotFoundError:
        pass
    for c in range(c0, c1 + 1):
        if c in done: continue
        if time.time() - T0 > maxsec:
            print('time limit, stopping before c =', c, flush=True); return
        t0 = time.time()
        n = n_of(c)
        eps, eta, th1, th3 = pins(c, n)
        X = nodes(c, n, eps, eta)
        rec = dict(c=c, n=n, eps=eps.str(20, radius=False), eta=eta.str(20, radius=False),
                   t_pins_nodes=time.time() - t0)
        rec["B"] = pass_B(c, n, X)
        rec["time"] = time.time() - t0
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(c, n, rec["B"]["ok"], round(rec["time"], 1), flush=True)
    print("DONE", c0, c1, flush=True)

if __name__ == "__main__":
    main()
