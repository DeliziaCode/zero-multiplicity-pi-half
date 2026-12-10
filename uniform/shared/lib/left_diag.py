#!/usr/bin/env python3
"""Left-layer cell integrals including node 1 (the sliver node) and the diagonal entries.

Extends left_cells by node 1 and by diagonal entries computed through divided differences with hyper-dual numbers
(hyperdual.py). Rows j = 1..K0, cells k >= 2. Library module (python-flint balls).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyperdual as J
from hyperdual import DT
import pin_model as R
from pin_model import AD, arb, PI
import left_cells as C1


class Conv2(C1.Conv):
    def lifted(self):
        if not hasattr(self, "_L"):
            self._L = dict(u=DT(self.u), nu=DT(self.nu), e=DT(self.e), X=DT(self.X), r=DT(self.r))
        return self._L

    def node(self, j):
        if j != 1:
            return super().node(j)
        if 1 in self.cache:
            return self.cache[1]
        # sliver node: rescaled so that no 0/0 at u = 0 occurs (formulas of pin_model.Model.quantities)
        u, nu, e, X, Y, Z, r = self.u, self.nu, self.e, self.X, self.V[1], self.V[2], self.r
        YZ = Y + Z
        vj = self.b + YZ * u / PI                               # theta_3/(pi u)
        s1 = R.sincA(PI * vj * u)
        Nj = nu * PI * PI * vj * vj * s1 * s1
        arg1 = u * (PI * self.b + YZ * u / 2)
        wt = nu * (PI * self.b + YZ * u / 2) * (YZ / 2) * R.sincA(arg1) * R.sincA(YZ * u * u / 2)   # (x_1 - 3)/u
        pp = vj + e
        sc_pp = R.sincA(PI * pp * u / 2)
        sc_Z = R.sincA(Z * u * u / 2)
        A3 = X * X + r * Z * Z * sc_Z * sc_Z
        B3 = r * PI * PI * pp * pp * sc_pp * sc_pp + X * X * u * u
        fm = (X - r * Z * Z * u * u * sc_Z * sc_Z / 2) / A3
        fp = (X - r * PI * PI * pp * pp * sc_pp * sc_pp / 2) / B3
        phi3 = u * (1 + u) / 2 + fm + u * u * fp
        d = dict(vj=vj, Nj=Nj, xj=3 + u * wt, wt=wt, A3B3=A3 * B3, phi3=phi3)
        self.cache[1] = d
        return d

    def Rj(self, j, td, t):
        if j != 1:
            return super().Rj(j, td, t)
        nd = self.node(1)
        return -nd["Nj"] * (nd["xj"] - 1) * (nd["wt"] / (nd["phi3"] * nd["A3B3"])) * td["Bmp"] * td["s"] / (4 * td["den"] * (t - nd["xj"]))

    def Bq_dt(self, p):
        L = self.lifted()
        sc = J.sincA(PI * p * L["u"] / 2)
        return L["r"] * PI * PI * p * p * sc * sc + L["X"] * L["X"] * L["u"] * L["u"]

    def tdata_dt(self, t, k):
        """t: DT.  returns dict of DT: v, psi = phase_k(t) = 2 Phi - (k+2) pi, Bmp, den = pi v sinc(pi v u)(t-1)(t-3)"""
        L = self.lifted()
        u, nu, e, X = L["u"], L["nu"], L["e"], L["X"]
        v = (2 / PI) * J.sqrtA(t / nu) * J.VA(t * u * u / nu)
        Tm = self.M.term(X, v - e, u)
        Tp = self.M.term(X, v + e, u)
        F = (PI / 2) * v - Tm - Tp
        psi = PI * (v - k) + 2 * u * F
        Bmp = self.Bq_dt(v - e) * self.Bq_dt(v + e)
        sv = J.sincA(PI * v * u)
        return dict(v=v, psi=psi, Bmp=Bmp, den=PI * v * sv * (t - 1) * (t - 3))

    def Rdiag(self, k, t, s=None):
        """R_k(t) for t (AD constant ball, within cell k), by divided difference: sinc(psi(t)) * Dtilde,
        Dtilde = int_0^1 psi_t(x_k + s (t - x_k)) ds enclosed with s in [0,1]"""
        nd = self.node(k)
        xk = nd["xj"]
        s = s if s is not None else arb("0.5 +/- 0.5")
        tau = xk + s * (t - xk)
        Dt = self.tdata_dt(DT(tau, AD(arb(1))), k)["psi"].b
        td = self.tdata_dt(DT(t), k)
        psi_t = td["psi"].a
        sinc = J.sincA(psi_t)
        den = td["den"].a
        Bmp = td["Bmp"].a
        return nd["Nj"] * (nd["xj"] - 1) * (nd["xj"] - 3) * (Bmp / nd["Bmp"]) * sinc * Dt / (4 * nd["phi"] * den)
