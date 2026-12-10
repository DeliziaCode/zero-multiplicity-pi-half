"""Certified largest node offsets x_k - k^2 and v_m - m^2 (Computation 'signs at the cell ends', Appendix A: y_k - k^2 <= 0.67876, v_m - m^2 <= 0.6747).

For each k in the list, the smallest c (bisection, certified at every u-piece) with N_k(vartheta(k^2 + c)) > 0 (left) and
Psi(w(m^2 + c)) - m pi > 0 (right), maximised over NP u-pieces of [0, 1/1000] (pieces lo..hi-1), tau in [0,1].
Usage: python3 cell_offsets.py NP lo hi K1,K2,...      (the note's run: 250 0 250 2,3,...,20)
Prints the largest certified offsets for the left and for the right nodes.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
NP = int(sys.argv[1]); lo = int(sys.argv[2]); hi = int(sys.argv[3]); ks = [int(z) for z in sys.argv[4].split(',')]
tau = arb(0).union(arb(1))
resL = {k: 0.0 for k in ks}; resR = {k: 0.0 for k in ks}
for i in range(lo, hi):
    P = params(urange(i, NP), tau)
    for k in ks:
        for (res, kind) in ((resL, 'L'), (resR, 'R')):
            def ok(c):
                v = vth(arb(k * k) + A(repr(c)), P['x'], P['sig'], P['q'])
                val = Nfun(P, k, v) if kind == 'L' else Psi(P, v) - k * PI
                return val.lower() > 0
            b = 1.0; a = max(res[k] - 1e-9, 0.0)   # known c needed >= res[k]-? (monotone in pieces: only need to test if res[k] passes)
            if ok(res[k]): continue
            a = res[k]
            for _ in range(14):
                mdl = (a + b) / 2
                if ok(mdl): b = mdl
                else: a = mdl
            res[k] = b
print("LEFT  max over pieces of certified (x_k-k^2) bound:", {k: round(v, 5) for k, v in resL.items()})
print("RIGHT max over pieces of certified (v_m-m^2) bound:", {k: round(v, 5) for k, v in resR.items()})
