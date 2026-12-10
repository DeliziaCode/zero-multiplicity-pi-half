"""Uniqueness of the pin pair on the Poincare-Miranda box: Jacobian determinant (Computation 'the pin box by the Poincare-Miranda theorem', Appendix A).

Explicit closed-form Jacobian M = d(Ha, Hb)/d(v1, v2) of the scaled pin system, enclosed over each of NP u-pieces of
[0, 1/1000], tau in [0,1], (v1, v2) in the whole box V1B x V2B (python-flint balls, 200 bits); the determinant is
enclosed and tested for 0.
Usage: python3 pm_uniq.py NP        (the note's run: 50)
       python3 pm_uniq.py fd        (finite-difference test of the Jacobian against the Taylor-model evaluation)
Prints the entries and determinant for the first and last piece and 'DET_NONZERO_ALL True/False'.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
def dA(P, p):
    u = P['u']; z = u * p * PI / 2; sc = z.sinc(); scd = sinc_d(z, 1)
    zz = u * p * PI; S = zz.sinc(); Sd = u * PI * sinc_d(zz, 1)
    W = P['X'] + p * p * PI * PI / 2 * sc * sc
    Wd = PI * PI * p * sc * sc + (PI * PI * p * p / 2) * 2 * sc * scd * (u * PI / 2)
    den = PI * p * S; dden = PI * (S + p * Sd)
    return W / den, (Wd * den - W * dden) / (den * den), 1 / (PI * p * S)
def jac(P):
    u = P['u']; X = P['X']; Y = P['Y']; e = P['e']; tha = vth(arb(1), P['x'], P['sig'], P['q']); thb = P['thb']
    a1, da1, ax1 = dA(P, e - tha); a2, da2, ax2 = dA(P, e + tha)
    g1 = 1 + u * u * a1 * a1; g2 = 1 + u * u * a2 * a2
    M11 = 2 * (ax1 / g1 - ax2 / g2); M12 = 2 * u / PI * (da1 / g1 - da2 / g2)
    Z = Y * u * u; SY = Z.sinc(); SYd = u * u * sinc_d(Z, 1); Zh = Z / 2; s = Zh.sinc(); sd = sinc_d(Zh, 1)
    D1 = X + (Y * Y * u * u / 2) * s * s; R = Y * SY / D1
    dD1 = Y * u * u * s * s + (Y * Y * u ** 4 / 2) * s * sd
    dR = (SY + Y * SYd) / D1 - Y * SY * dD1 / (D1 * D1)
    ab, dab, axb = dA(P, thb + e); gb = 1 + u * u * ab * ab
    M21 = 2 * R / D1 / (1 + R * R) - 2 * u * axb / gb
    M22 = -2 * dR / (1 + R * R) - 2 * u * u / PI * dab / gb
    return M11, M12, M21, M22
if __name__ == "__main__":
    if sys.argv[1] == "fd":   # finite-difference validation against TM-evaluated H at a thin u-domain
        import pm_box as B
        dom = "1/2000,1/100000000"; tau = A("1/3"); v1 = A("33"); v2 = A("-20"); h = A("1/1000")
        def Hv(a, b): ha, hb, _ = B.H(dom, tau, a, b); return ha.mid(), hb.mid()
        ha0, _ = Hv(v1 - h, v2); ha1, _ = Hv(v1 + h, v2); _, hb0 = Hv(v1, v2 - h); _, hb1 = Hv(v1, v2 + h)
        _, hbx0 = Hv(v1 - h, v2); _, hbx1 = Hv(v1 + h, v2); hay0, _ = Hv(v1, v2 - h); hay1, _ = Hv(v1, v2 + h)
        u = A("1/2000").union(A("1/2000") + A("1/100000000")); P = params(u, tau, v1, v2)
        J = jac(P)
        print("FD  M11", (ha1 - ha0) / (2 * h), "M12", (hay1 - hay0) / (2 * h), "M21", (hbx1 - hbx0) / (2 * h), "M22", (hb1 - hb0) / (2 * h))
        print("EXP M11", J[0].mid().str(12), "M12", J[1].mid().str(12), "M21", J[2].mid().str(12), "M22", J[3].mid().str(12))
    else:
        NP = int(sys.argv[1]); tau = arb(0).union(arb(1)); worst = None; allok = True
        for i in range(NP):
            P = params(urange(i, NP), tau); a, b, c, d = jac(P); det = imul(a, d) - imul(b, c)
            ok = det.upper() < 0 or det.lower() > 0; allok &= ok
            if i in (0, NP - 1): print("piece", i, "M11", fl(a, 4), "M12", fl(b, 6), "M21", fl(c, 4), "M22", fl(d, 4), "det", fl(det, 4))
        print("DET_NONZERO_ALL", allok)
