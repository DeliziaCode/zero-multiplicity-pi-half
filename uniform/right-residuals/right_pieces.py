#!/usr/bin/env python3
"""Per-entry enclosures of the right section (Computation 'sections' of Appendix B, right rows; input of Computation 'right residual table',
Appendix C), computed with the right-row interval program.

On the u-pieces i = lo..hi-1 of 200 pieces of [0, 1e-3] (pieces 0..99 cover u <= 5e-4, i.e. every c >= 1998), with NS = 400 sub-intervals per
cell, tau in [0,1], (X, Y) in the node box: for every entry (m, k) of the 20 x 20 right section the maximum over the pieces of
|I_mk - delta_mk| (upper end, rounded up) and the signed hull of I_mk - delta_mk.
Arithmetic: python-flint balls (shared/lib/member_right.py, member_lib.py).
Usage: python3 right_pieces.py lo hi      (the note's runs: 0 50 and 50 100, writing output/right454-0-50.json, output/right454-50-100.json)
Prints: 'piece i' per finished piece and 'done'.
"""
import sys, os, json, math
lo, hi = int(sys.argv[1]), int(sys.argv[2])
sys.argv = ["x", "200", str(lo), str(hi), "400"]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
HERE = os.path.dirname(os.path.abspath(__file__))
import member_right as AR
from member_lib import urange, params
U = {}; H = {}
for i in range(lo, hi):
    u = urange(i, 200); P = params(u, AR.tau)
    I, nodes, vj = AR.piece(P)
    for m in range(1, 21):
        for k in range(1, 21):
            v = I[m][k] - (1 if m == k else 0)
            up = math.nextafter(float(v.abs_upper()), math.inf)
            U["%d,%d" % (m, k)] = max(U.get("%d,%d" % (m, k), 0.0), up)
            l_, h_ = float(v.lower()), float(v.upper())
            o = H.get("%d,%d" % (m, k), [math.inf, -math.inf]); H["%d,%d" % (m, k)] = [min(o[0], l_), max(o[1], h_)]
    print("piece", i, flush=True)
os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
json.dump(dict(U=U, H=H), open(os.path.join(HERE, "output", "right454-%d-%d.json" % (lo, hi)), "w"))
print("done")
