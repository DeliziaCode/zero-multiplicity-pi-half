#!/usr/bin/env python3
"""Enclosure of the sliver-node offset (Lemma 'the sliver width', Appendix A; Computation 'the member box').

Ball enclosure, valid for every real u = 1/(c+2) in (0, 1/den] and tau in [0,1], of wt = (x_1 - 3)/u (the sliver node is
x_1 = 3 + u*wt), so that theta_1 = x_1 - 3 <= u * wt_hi. Uses the tail box of the model with K = 4 unknown nodes.
Usage: python3 theta1.py den        (the note quotes den = 1000)
Prints one line: u0, the base value and remainder of wc, the range of wt over the box, and the bound on theta_1.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
from pin_model import *
den = int(sys.argv[1])
M = Model(4)
ok, vb, info = tail(M, 1.0 / den)
assert ok
q = tail_quantities(M, vb, info)
Q0, R, full = q["wc"]
# wc = wt (1 - 2u): wt = wc/(1-2u); full = enclosure of wc over the whole u-box
u0 = arb(1) / den
wt = full / (1 - 2 * arb(0).union(u0))
print("u0 = 1/%d: wc base %s, remainder R %s, wt over box [%.9g, %.9g]; theta_1 <= u * %.9g" % (
    den, Q0.str(10), R.str(6), float(wt.lower()), float(wt.upper()), float(wt.upper())))
