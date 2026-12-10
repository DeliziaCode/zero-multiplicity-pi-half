#!/usr/bin/env python3
"""Left-layer cell integrals: enclosure of |I_jk(c) - I_jk(inf)| <= u E_jk (Appendices A and B).

I_jk(c) is the integral of the Lagrange basis R_j over the cell [k^2, k^2+1] for finite c; the bound holds for every
real u = 1/(c+2) in (0, u0] and tau in [0,1], for 2 <= j != k <= K0 (ball arithmetic, mean value form over the
parameter box of 'the member box'). Scaled form of R_j: see the closed form of Lemma 'the closed form' (Appendix A).
Usage: python3 left_cells.py K0 den NS   (u0 = 1/den, NS sub-intervals per cell)
Prints one line 'j=.. k=.. E=..' per entry.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pin_model import *
import pin_model as R


def sinA(x):
    return unary(x, x.v.sin(), x.v.cos())


def sqrtA(x):
    return unary(x, x.v.sqrt(), 1 / (2 * x.v.sqrt()))


class Conv:
    def __init__(self, M, V, u, tau):
        self.M = M
        self.V, self.u, self.tau = V, u, tau
        C = M.common(u, tau)
        self.b, self.nu = C["b"], C["nu2"]
        self.X = V[0]
        self.e = self.b + V[1] * u / PI
        self.r = 1 + V[0] * u * u
        self.cache = {}

    def Bq(self, p):
        sc = sincA(PI * p * self.u / 2)
        return self.r * PI * PI * p * p * sc * sc + self.X * self.X * self.u * self.u, sc

    def fq(self, p):
        B, sc = self.Bq(p)
        return B, (self.X - self.r * PI * PI * p * p * sc * sc / 2) / B

    def node(self, j):
        if j in self.cache:
            return self.cache[j]
        u, nu, e = self.u, self.nu, self.e
        xi = self.V[3 + (j - 2)]
        vj = j + xi * u
        s1 = sincA(PI * vj * u)
        s2 = sincA(PI * vj * u / 2)
        Nj = nu * PI * PI * vj * vj * s1 * s1
        xj = nu * PI * PI * vj * vj * s2 * s2 / 4
        Bm, fm = self.fq(vj - e)
        Bp, fp = self.fq(vj + e)
        phi = (1 + u) / 2 + u * (fm + fp)
        d = dict(vj=vj, Nj=Nj, xj=xj, Bmp=Bm * Bp, phi=phi)
        self.cache[j] = d
        return d

    def tdata(self, t, k):
        """quantities depending on t (AD, ball) and the cell index k"""
        u, nu, e, X = self.u, self.nu, self.e, self.X
        v = (2 / PI) * sqrtA(t / nu) * VA(t * u * u / nu)
        Tm = self.M.term(X, v - e, u)
        Tp = self.M.term(X, v + e, u)
        F = (PI / 2) * v - Tm - Tp
        phase = PI * (v - k) + 2 * u * F
        Bm, _ = self.Bq(v - e)
        Bp, _ = self.Bq(v + e)
        sv = sincA(PI * v * u)
        sgn = (-1) ** k
        return dict(v=v, s=sinA(phase) * sgn, Bmp=Bm * Bp, den=PI * v * sv * (t - 1) * (t - 3))

    def Rj(self, j, td, t):
        nd = self.node(j)
        return ((-1) ** j) * nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) * (td["Bmp"] / nd["Bmp"]) * td["s"] / (4 * nd["phi"] * td["den"] * (t - nd["xj"]))


def eval_cell(M, Vf, uf, tau, K0, ks, js, NS, mode):
    """For each cell k in ks, each j in js (j != k): enclosure of int over the cell of Q (sum over NS sub-intervals).
    mode 'val'  : Vf, uf AD (value at the point/box; gradients ignored) -> returns ball of integral (value)
    mode 'mv'   : returns ball of integral of (d_u f + sum d_Vi f v_i) with v = box (given in Vf's extra attribute)"""
    pass


def run(K0, u0, NS, ks=None, js=None, tau=None, verbose=True):
    M = Model(K0)
    m = M.m
    ok, vb, info = tail(M, u0, verbose=False)
    if not ok:
        print("tail FAILED at K0 = %d, u0 = %g" % (K0, u0), flush=True)
        return None
    if verbose:
        print("tail ok K0=%d u0=%g; v boxes: %s" % (K0, u0, " ".join("[%.1f,%.1f]" % (float(b.lower()), float(b.upper())) for b in vb[:3] + vb[-2:])), flush=True)
    V0, uint = info["V0"], info["uint"]
    tau = info["tau"]
    Qt = tail_quantities(M, vb, info)
    shifts = {}
    for k in range(2, K0 + 1):
        q0, Rr, qv = Qt["x%d" % k]
        # x_k - k^2 in u * R_k (mean-value form, as in the tail mode of pin_model), u in (0, u0]; ball product loses the sign, so use endpoints
        rl, ru = float(Rr.lower()), float(Rr.upper())
        shifts[k] = (0.0 if rl > 0 else min(0.0, rl * u0), max(0.0, ru) * u0)
    if verbose:
        print("x_k - k^2 over the box (rigorous enclosure; node stays in its cell [k^2, k^2+1] iff 0 <= lo and hi < 1): max hi %.4f at k=%d, min lo %.2e; table k=2,5,10,20: %s" % (
            max(v[1] for v in shifts.values()), max(shifts, key=lambda k: shifts[k][1]), min(v[0] for v in shifts.values()),
            " ".join("[%.4g,%.4g]" % shifts[k] for k in (2, 5, 10, 20) if k in shifts)), flush=True)
        print("cell membership certified (0 <= x_k - k^2 and x_k - k^2 < 1) for k in %s; NOT certified for k in %s" % (
            [k for k in shifts if shifts[k][0] >= 0 and shifts[k][1] < 1], [k for k in shifts if not (shifts[k][0] >= 0 and shifts[k][1] < 1)]), flush=True)
    Vb = [M.var(i, V0[i] + uint * vb[i]) for i in range(m)]
    uu = M.var(m, uint)
    Vz = [AD(x) for x in V0]
    uz = AD(arb(0))
    CB = Conv(M, Vb, uu, tau)
    CZ = Conv(M, Vz, uz, tau)
    ks = ks or list(range(2, K0 + 1))
    js = js or list(range(2, K0 + 1))
    res = {}
    t0 = time.time()
    for k in ks:
        h = arb(1) / NS
        accR = {j: arb(0) for j in js}   # int of (d_u f + sum d_V f v)
        accI = {j: arb(0) for j in js}   # int of f at u = 0 (limit entry, coarse ball)
        for s in range(NS):
            t = arb(k * k) + h * s + arb("0.5 +/- 0.5") * h
            tt = AD(t)
            tdB = CB.tdata(tt, k)
            tdZ = CZ.tdata(tt, k)
            for j in js:
                if j == k:
                    continue
                q = CB.Rj(j, tdB, tt)
                Rm = q.g[m]
                for i in range(m):
                    Rm = Rm + q.g[i] * vb[i]
                accR[j] = accR[j] + h * Rm
                accI[j] = accI[j] + h * CZ.Rj(j, tdZ, tt).v
        for j in js:
            if j == k:
                continue
            res[(j, k)] = (accR[j], accI[j])
        if verbose:
            print("cell k=%d done (%.0fs)" % (k, time.time() - t0), flush=True)
    return res, vb


if __name__ == "__main__":
    K0 = int(sys.argv[1]); den = int(sys.argv[2]); NS = int(sys.argv[3])
    out = run(K0, 1.0 / den, NS)
    if out:
        res, vb = out
        js = sorted({j for (j, k) in res})
        print("E_jk = sup |R| over intervals (|I(c) - I(inf)| <= u E_jk); I(inf) coarse in brackets")
        for (j, k), (a, I) in sorted(res.items()):
            E = max(abs(float(a.lower())), abs(float(a.upper())))
            print("j=%d k=%d  E=%.6g  R in [%.5g, %.5g]  I_lim~%.6g +- %.2g" % (j, k, E, float(a.lower()), float(a.upper()), float(I.mid()), float(I.rad())))
