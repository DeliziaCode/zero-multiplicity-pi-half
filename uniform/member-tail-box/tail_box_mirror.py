"""Krawczyk enclosure of the mirror member over the tail box (Computation 'the member box', Appendix A, mirror system).

Same as tail_box.py for the mirror model ModelR(20) (unknowns X, Y, zeta_1..zeta_20): for u = 1/(c+2) in (0, 1/den]
and tau in [0,1], v in the printed box (python-flint balls, 200 bits); then the derived quantities.
Usage: python3 tail_box_mirror.py den       (the note uses den = 2000)
Prints: 'den .. ModelR ok True', the boxes v_X, v_Y, v_zeta_m, the limits V0, and the quantities Q.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pin_model import *
import pin_model as R
from mirror_model import ModelR
from flint import arb
den = int(sys.argv[1])
M = ModelR(20)
ok, vb, info = R.tail(M, 1.0 / den, verbose=False)
print("den", den, "ModelR ok", ok)
names = ["X", "Y"] + ["zeta%d" % k for k in range(1, 21)]
for nm, v in zip(names, vb):
    print("v_%s [%.5f, %.5f]" % (nm, float(v.lower()), float(v.upper())))
for nm, x0 in zip(names, info["V0"]):
    print("V0 %s %.8f" % (nm, float(x0.mid())))
TQ = R.tail_quantities(M, vb, info)
for k, (q0, Rr, qv) in TQ.items():
    print("Q %s Q0 %.8f R [%.5f, %.5f] value [%.6f, %.6f]" % (k, float(q0.mid()), float(Rr.lower()), float(Rr.upper()), float(qv.lower()), float(qv.upper())))
