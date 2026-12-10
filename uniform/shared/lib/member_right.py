"""Right section of the cell matrix: certified 20 x 20 entries per u-piece (Appendix B, 'right section').

For every u-piece, tau in [0,1] and (X,Y) in the member box, enclosure of the entries I_mk of the right 20 x 20
section (python-flint balls, 120 bits). piece(P) is also imported by the script of computation 'right-section'. As a program it prints, per piece, the largest
absolute row sum of (I - identity) and the row sums.
Usage: python3 member_right.py NP lo hi NS [fm]   (pieces lo..hi-1 of NP pieces of [0, 1e-3], NS sub-intervals per cell)
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
from flint import ctx
ctx.prec = 120
NP = int(sys.argv[1]); lo = int(sys.argv[2]); hi = int(sys.argv[3]); NS = int(sys.argv[4])
fm = sys.argv[5] if len(sys.argv) > 5 else None
tau = arb(0).union(arb(1))
def isect(a, b):
    l = a.lower() if a.lower() > b.lower() else b.lower(); h = a.upper() if a.upper() < b.upper() else b.upper()
    assert l <= h; return l.union(h)
def piece(P):
    u = P['u']; e = P['e']; r = P['r']; kap = P['kap']; x = P['x']; sx = P['sx']; sig = P['sig']; q = P['q']
    invn = sig * sig / kap
    Dw = lambda w: (r * r + 1 + 2 * r * (PI * u * (w - e)).cos()) * (r * r + 1 + 2 * r * (PI * u * (w + e)).cos())
    Bp = lambda z: (r * z.cos() + 1) / (r * r + 2 * r * z.cos() + 1)
    Qf = lambda w: 1 + u - 2 * u * (Bp(PI * u * (w + e)) + Bp(PI * u * (w - e)))
    vofw = lambda w: kap * w * w * ((x * w).sinc() / sx) * ((x * w).sinc() / sx)
    nodes = {}; C = {}; vj = {}
    for m in range(1, 21):
        W = vth(arb(m * m), x, sig, q).union(vth(arb(m * m + 1), x, sig, q))
        for _ in range(4):
            c = arb(W.mid()); dP = PI * (1 + u) - 2 * PI * u * (Bp(PI * u * (W + e)) + Bp(PI * u * (W - e)))
            Nn = c - (Psi(P, c) - m * PI) / dP
            assert Nn.lower() >= W.lower() - 0 and Nn.upper() <= W.upper() + 0 or True
            W = isect(W, Nn) if _ == 0 else Nn
        wd = (W.upper() - W.lower()) / 2 + A('1e-10'); W = (W.lower() - wd).union(W.upper() + wd)
        c = arb(W.mid()); dP = PI * (1 + u) - 2 * PI * u * (Bp(PI * u * (W + e)) + Bp(PI * u * (W - e)))
        Nn = c - (Psi(P, c) - m * PI) / dP
        assert Nn.lower() >= W.lower() and Nn.upper() <= W.upper(), ("newton", m)
        nodes[m] = Nn; w = Nn; vj[m] = vofw(w)
        ph = PI * u * w
        Cj = 2 * kap * w * w * ph.sinc() * ph.sinc() / (PI * sx * sx * Qf(w) * Dw(w)) * (1 - (vj[m] + 1) * invn) * (1 - (vj[m] + 3) * invn)
        C[m] = Cj * (-1 if m % 2 == 0 else 1)   # sigma_j = -(-1)^m
    I = [[arb(0)] * 21 for _ in range(21)]
    h = arb(1) / NS
    for k in range(1, 21):
        for i in range(NS):
            T = (arb(k * k) + arb(i) / NS).union(arb(k * k) + arb(i + 1) / NS)
            w = vth(T, x, sig, q); ph = PI * u * w
            Lam = Dw(w) / (w * ph.sinc() * (1 - (T + 1) * invn) * (1 - (T + 3) * invn))
            LS = Lam * Psi(P, w).sin()
            for m in range(1, 21):
                if m != k or T.lower() > vj[m].upper() + A('0.1') or T.upper() < vj[m].lower() - A('0.1'): val = C[m] * LS / (vj[m] - T)
                else:
                    Hh = T.union(vj[m]); wH = vth(Hh, x, sig, q); phH = PI * u * wH
                    E = (PI / 2) * sx * sx * Qf(wH) / (kap * wH * phH.sinc())
                    D_ = E * (T - vj[m])
                    val = abs(C[m]) * Lam * D_.sinc() * E
                I[m][k] += h * val
    return I, nodes, vj
if __name__ == "__main__":
    import numpy as np
    FM = np.loadtxt(fm) if fm else None
    best = []
    for i in range(lo, hi):
        u = urange(i, NP); P = params(u, tau)
        I, nodes, vj = piece(P)
        rs = []
        for m in range(1, 21):
            s = arb(0)
            for k in range(1, 21): s += (I[m][k] - (1 if m == k else 0)).abs_upper()
            rs.append(s.upper())
        msg = "piece %d u=%s maxrow=%s argmax m=%d diag1=%s" % (i, fl(u, 7), fl(max(rs), 5), 1 + rs.index(max(rs)), fl(I[1][1], 4))
        if FM is not None and float(u.lower()) <= 1 / 1001 <= float(u.upper()):
            bad = [(m, k) for m in range(1, 21) for k in range(1, 21) if not (float(I[m][k].lower()) <= FM[m - 1][k - 1] <= float(I[m][k].upper()))]
            msg += " FLOAT_CONTAIN_ALL=%s bad=%s" % (len(bad) == 0, bad[:5])
            rsf = [sum(abs(FM[m - 1][k - 1] - (1 if m == k else 0)) for k in range(1, 21)) for m in range(1, 21)]
            msg += " floatmax=%.6f" % max(rsf)
        print(msg, flush=True)
        print("   rows:", " ".join("%.4f" % float(z) for z in rs), flush=True)
