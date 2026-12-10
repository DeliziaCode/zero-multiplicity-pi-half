#!/usr/bin/env python3
"""Mirror model for the right layer (Appendix A, 'the mirror system').

Near the right end write theta = pi - phi, v = n - t and nodes v_m = n sin^2(phi_m/2) near m^2, m = 1..K. With
u = 1/(c+2), phi = pi u th', th'_m = m + zeta_m u, e = b + Y u/pi, r = 1 + X u^2,
  w_pm = pi u (th' pm e),  A(w) = q U(q),  q = w sinc(w)/(r + cos w),  U(q) = atan(q)/q,
  K_pm = sinc(w_pm) U(q_pm)/(r + cos w_pm),
  G(phi) = pi (1+u) th' - 2 pi u [(th'+e) K_+ + (th'-e) K_-],  node m: G = m pi,
  E'_m = [G(phi_m) - m pi]/u = 0.
Unknowns (X, Y, zeta_1..zeta_K); equations G1, G2 (as in the left model) and E'_m. Library module (python-flint balls).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyperdual as J
from hyperdual import DT
import pin_model as R
from pin_model import *
from pin_model import sincA, cosA, atanA
sincA = J.sincA; cosA = J.cosA; atanA = J.atanA


class ModelR(Model):
    def __init__(self, K):
        self.K = K
        self.ks = list(range(1, K + 1))
        self.m = 2 + K
        self.NV = self.m + 1
        R.NV = self.NV

    def KK(self, th, e, u, r):
        """K_+ and K_- at th' (AD/DT) : sinc(w) U(q) / (r + cos w), w = pi u (th' +- e)"""
        out = []
        for sgn in (1, -1):
            w = PI * u * (th + sgn * e)
            sc = J.sincA(w)
            q = w * sc / (r + J.cosA(w))
            out.append(sc * J.UA(q) / (r + J.cosA(w)))
        return out

    def Gphase(self, th, e, u, r):
        Kp, Km = self.KK(th, e, u, r)
        return PI * (1 + u) * th - 2 * PI * u * ((th + e) * Kp + (th - e) * Km), Kp, Km

    def equations(self, V, u, tau, extra=False):
        X, Y = V[0], V[1]
        C = self.common(u, tau)
        b, f, a = C["b"], C["f"], C["a"]
        e = b + Y * u / PI
        G1 = (PI / 2) * f + (PI / 2) * a + self.term(X, e - a, u) - self.term(X, e + a, u)
        G2 = (PI / 2) * b * (1 + u) - atanA(self.Kf(X, Y, u)) + PI / 2 - u * self.term(X, b + e, u) - PI
        r = 1 + X * u * u
        eqs = [G1, G2]
        for mm, ze in zip(self.ks, V[2:]):
            th = mm + ze * u
            Kp, Km = self.KK(th, e, u, r)
            eqs.append(PI * (mm + ze * (1 + u)) - 2 * PI * ((th + e) * Kp + (th - e) * Km))
        return eqs, dict(C=C, e=e)


_limitV_left = R.limitV


def limitV(M):
    if isinstance(M, ModelR):
        X0 = PI * PI / 2
        Y0 = X0 * ((PI * (SQ3 - 1) / 2).tan())
        return [X0, Y0] + [arb(m) for m in M.ks]
    return _limitV_left(M)


R.limitV = limitV


def _quantities(self, V, u, tau):
    """v_m = n sin^2(phi_m/2) = nu pi^2 th'^2 sinc^2(pi u th'/2)/4 as AD (m = 1..K)"""
    C = self.common(u, tau)
    nu = C["nu2"]
    out = {}
    for mm, ze in zip(self.ks, V[2:]):
        th = mm + ze * u
        sc = sincA(PI * th * u / 2)
        out["x%d" % mm] = nu * PI * PI * th * th * sc * sc / 4
    return out


ModelR.quantities = _quantities


class ConvR:
    def __init__(self, M, V, u, tau):
        self.M, self.V, self.u, self.tau = M, V, u, tau
        C = M.common(u, tau)
        self.b, self.nu = C["b"], C["nu2"]
        self.X = V[0]
        self.e = self.b + V[1] * u / PI
        self.r = 1 + V[0] * u * u
        self.cache = {}

    def Pm(self, th, u, e, r):
        """prod_pm (r^2 + 2 r cos w_pm + 1)/r^2,  w_pm = pi u (th pm e)"""
        out = 1
        for sg in (1, -1):
            w = PI * u * (th + sg * e)
            out = out * (r * r + 2 * r * J.cosA(w) + 1)
        return out / (r * r * r * r)

    def node(self, j):
        if j in self.cache:
            return self.cache[j]
        u, nu, e, r = self.u, self.nu, self.e, self.r
        th = j + self.V[1 + j] * u
        s1 = sincA(PI * th * u)
        s2 = sincA(PI * th * u / 2)
        Nj = nu * PI * PI * th * th * s1 * s1
        vj = nu * PI * PI * th * th * s2 * s2 / 4
        S = 0
        for sg in (1, -1):
            cw = cosA(PI * u * (th + sg * e))
            S = S + (r * cw + 1) / (r * r + 2 * r * cw + 1)
        phiR = (1 + u) / 2 - u * S
        d = dict(th=th, Nj=Nj, vj=vj, Pm=self.Pm(th, u, e, r), phiR=phiR)
        self.cache[j] = d
        return d

    def lifted(self):
        if not hasattr(self, "_L"):
            self._L = dict(u=DT(self.u), nu=DT(self.nu), e=DT(self.e), r=DT(self.r))
        return self._L

    def tdata(self, v, k):
        """v: DT.  th' (position), phase psi' = G - k pi, Pm, sinc(pi u th')"""
        L = self.lifted()
        u, nu, e, r = L["u"], L["nu"], L["e"], L["r"]
        th = (2 / PI) * J.sqrtA(v / nu) * J.VA(v * u * u / nu)
        G, Kp, Km = self.M.Gphase(th, e, u, r)
        psi = G - k * PI
        return dict(th=th, psi=psi, Pm=self.Pm(th, u, e, r), sv=J.sincA(PI * u * th))

    def Rj(self, j, k, vv):
        """R_j on the right cell k (v in vv, an AD constant ball); j != k"""
        nd = self.node(j)
        td = self.tdata(DT(vv), k)
        u, nu = self.u, self.nu
        d = nd["vj"] - vv
        rho1 = 1 - u * u * d / (nu - u * u * (vv + 1))
        rho3 = 1 - u * u * d / (nu - u * u * (vv + 3))
        sgn = (-1) ** (j + k + 1)
        return sgn * nd["Nj"] * rho1 * rho3 * (td["Pm"].a / nd["Pm"]) * J.sinA(td["psi"].a) / (4 * nd["phiR"] * PI * td["th"].a * td["sv"].a * d)

    def Rdiag(self, k, vv, s=None):
        nd = self.node(k)
        s = s if s is not None else arb("0.5 +/- 0.5")
        xk = nd["vj"]
        tau_ = xk + s * (vv - xk)
        Dt = self.tdata(DT(tau_, AD(arb(1))), k)["psi"].b
        td = self.tdata(DT(vv), k)
        u, nu = self.u, self.nu
        d = nd["vj"] - vv
        rho1 = 1 - u * u * d / (nu - u * u * (vv + 1))
        rho3 = 1 - u * u * d / (nu - u * u * (vv + 3))
        return nd["Nj"] * rho1 * rho3 * (td["Pm"].a / nd["Pm"]) * J.sincA(td["psi"].a) * Dt / (4 * nd["phiR"] * PI * td["th"].a * td["sv"].a)
