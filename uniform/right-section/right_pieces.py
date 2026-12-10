#!/usr/bin/env python3
"""Right-section entry enclosures (Computation 'sections' (c), Appendix B): per-entry enclosures of the 20 x 20 right-section cell
integrals I_mk - delta_mk, from piece() of member_right.py, on the u-pieces i = lo..hi-1 of 200 pieces of [0, 1e-3]
(pieces 0..99 cover u <= 5e-4, i.e. every c >= 1998), 400 sub-intervals per cell, tau in [0,1], (X,Y) in the member box
(python-flint balls). Writes, per entry (key 'm,k'), U = the maximum over the pieces of the upper end of |I_mk - delta_mk|
(upward-rounded float) and H = the signed hull, to output/right_pieces-<lo>-<hi>.json.
Usage: python3 right_pieces.py lo hi      (the note's runs: 0 50 and 50 100; prints 'piece i' and 'done')
"""
import sys, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
sys.argv = ["x", "200", str(lo), str(hi), "400"]
sys.path.insert(0, os.path.join(HERE, '..', 'shared', 'lib'))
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
json.dump(dict(U=U, H=H), open(os.path.join(HERE, "output", "right_pieces-%d-%d.json" % (lo, hi)), "w"))
print("done")
