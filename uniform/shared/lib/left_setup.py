#!/usr/bin/env python3
"""Left-layer setup and diagonal / node-1-row enclosures.

setup(K0, u0) builds the model, its Krawczyk tail box (as in 'the member box') and the cell evaluator used by the
scripts of Appendices A and B. As a program: enclosure of | I_jk(c) - I_jk(inf) | <= u E_jk for the diagonal j = k
(2 <= k <= K0) and for the node-1 row (j = 1, cells 2 <= k <= K0), for every real u in (0, u0], tau in [0,1].
Usage: python3 left_setup.py K0 den NS [diag|row1|both]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import left_diag as C2
from left_diag import Conv2, DT
from pin_model import *
import pin_model as R


def setup(K0, u0):
    M = Model(K0)
    m = M.m
    ok, vb, info = tail(M, u0, verbose=False)
    assert ok, "tail failed"
    V0, uint, tau = info["V0"], info["uint"], info["tau"]
    Vb = [M.var(i, V0[i] + uint * vb[i]) for i in range(m)]
    uu = M.var(m, uint)
    Vz = [AD(x) for x in V0]
    uz = AD(arb(0))
    return M, m, vb, Conv2(M, Vb, uu, tau), Conv2(M, Vz, uz, tau)


def run(K0, u0, NS, what="both", ks=None):
    M, m, vb, CB, CZ = setup(K0, u0)
    res = {}
    t0 = time.time()
    h = arb(1) / NS
    for k in (ks or range(2, K0 + 1)):
        accD = arb(0); accD0 = arb(0); acc1 = arb(0); acc10 = arb(0)
        for s in range(NS):
            t = arb(k * k) + h * s + arb("0.5 +/- 0.5") * h
            tt = AD(t)
            if what in ("diag", "both"):
                q = CB.Rdiag(k, tt)
                Rm = q.g[m]
                for i in range(m):
                    Rm = Rm + q.g[i] * vb[i]
                accD = accD + h * Rm
                accD0 = accD0 + h * CZ.Rdiag(k, tt).v
            if what in ("row1", "both"):
                tdB = CB.tdata(tt, k)
                q = CB.Rj(1, tdB, tt)
                Rm = q.g[m]
                for i in range(m):
                    Rm = Rm + q.g[i] * vb[i]
                acc1 = acc1 + h * Rm
                acc10 = acc10 + h * CZ.Rj(1, CZ.tdata(tt, k), tt).v
        if what in ("diag", "both"):
            res[(k, k)] = (accD, accD0)
        if what in ("row1", "both"):
            res[(1, k)] = (acc1, acc10)
        print("cell k=%d done (%.0fs)" % (k, time.time() - t0), flush=True)
    return res


if __name__ == "__main__":
    K0 = int(sys.argv[1]); den = int(sys.argv[2]); NS = int(sys.argv[3]); what = sys.argv[4] if len(sys.argv) > 4 else "both"
    res = run(K0, 1.0 / den, NS, what)
    for (j, k), (a, I) in sorted(res.items()):
        E = max(abs(float(a.lower())), abs(float(a.upper())))
        print("j=%d k=%d  E=%.6g  R in [%.5g, %.5g]  I_lim~%.6g +- %.2g" % (j, k, E, float(a.lower()), float(a.upper()), float(I.mid()), float(I.rad())))
