"""Krawczyk enclosure of the member over the tail box (Computation 'the member box', Appendix A), left model.

For u = 1/(c+2) in (0, 1/den] and tau in [0,1] the scaled unknowns V = (X, Y, Z, xi_2, ..., xi_K) of the member are
written V = V0 + u v (V0 the limit); an interval Krawczyk operator (python-flint balls, 200 bits) proves that v lies in
the printed box. Also printed: the hull of V, and for each derived quantity Q (eps c^2, eta c, w c, W1/W2, x_k - k^2)
its limit Q0, the enclosure R of (Q - Q0)/u and the value range over the box.
Usage: python3 tail_box.py den K0      (the note uses den = 2000, K0 = 20)
Prints: 'den .. K0 .. ok True', the boxes v_X, v_Y, v_Z, v_xi_k, the hulls, the quantities Q, and wtilde.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pin_model import *
import pin_model as R
from flint import arb
den = int(sys.argv[1]); K0 = int(sys.argv[2])
M = R.Model(K0)
ok, vb, info = R.tail(M, 1.0 / den, verbose=False)
print("den", den, "K0", K0, "ok", ok)
names = ["X", "Y", "Z"] + ["xi%d" % k for k in range(2, K0 + 1)]
for nm, v in zip(names, vb):
    print("v_%s [%.5f, %.5f]" % (nm, float(v.lower()), float(v.upper())))
V0 = info["V0"]; uint = info["uint"]
for nm, x0, v in zip(names, V0, vb):
    h = x0 + uint * v
    print("hull %s [%.8f, %.8f]" % (nm, float(h.lower()), float(h.upper())))
TQ = R.tail_quantities(M, vb, info)
for k, (q0, Rr, qv) in TQ.items():
    print("Q %s Q0 %.8f R [%.5f, %.5f] value [%.6f, %.6f]" % (k, float(q0.mid()), float(Rr.lower()), float(Rr.upper()), float(qv.lower()), float(qv.upper())))
wtb = TQ["wc"][2] / (1 - 2 * arb(0).union(arb(1)/den))
print("wtilde [%.6f, %.6f]" % (float(wtb.lower()), float(wtb.upper())))
