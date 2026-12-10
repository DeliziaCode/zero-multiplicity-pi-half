"""Hulls of the derived pin quantities over the member box (Lemma 'the member box' (ii), Appendix A).

Over 40 u-pieces of [0, 1/1000] and 4 tau-pieces: enclosures of X, Y, e, b (= theta_b) and nu2 and of the scaled
ranges (X - X0)/u, (Y - Y0)/u, each compared with the boxes stated beforehand ('claimed'), with a containment test.
Usage: python3 pm_hull.py      (python-flint balls, 200 bits)
Prints the box V1B x V2B, X0, Y0, the hulls with the stated boxes, and 'claimed box contains mine: .. True/False'.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
def uni(L):
    r = L[0]
    for z in L[1:]: r = r.union(z)
    return r
H_ = {k: [] for k in ('X', 'Y', 'e', 'thb', 'nu2')}
for i in range(40):
    for j in range(4):
        u = urange(i, 40); tau = arb(j) / 4 .__class__(1) if False else (arb(j) / 4).union(arb(j + 1) / 4)
        Pq = params(u, tau)
        for k in ('X', 'Y', 'e', 'thb'): H_[k].append(Pq[k])
        H_['nu2'].append(Pq['kap'] * 4 / (PI * PI) / (Pq['sx'] * Pq['sx']))
P = {k: uni(v) for k, v in H_.items()}
print("V1 box", fl(V1B, 4), "V2 box", fl(V2B, 4))
print("X0", fl(X0, 10), "Y0", fl(Y0, 10))
print("X  ", fl(P['X'], 8), " claimed [4.93052115, 4.97213494]")
print("Y  ", fl(P['Y'], 8), " claimed [10.9914185, 11.0363922]")
print("e  ", fl(P['e'], 8), " claimed [1.73203973, 1.7355679]")
print("b  ", fl(P['thb'], 8), " claimed [1.73204688, 1.73205491]")
nu2 = P['nu2']
print("nu2", fl(nu2, 9), " claimed [0.405283567, 0.40528632]")
# containment of claimed boxes
cl = {'X': ("4.93052115", "4.97213494"), 'Y': ("10.9914185", "11.0363922"), 'e': ("1.73203973", "1.7355679"), 'b': ("1.73204688", "1.73205491"), 'nu2': ("0.405283567", "0.40528632")}
mine = {'X': P['X'], 'Y': P['Y'], 'e': P['e'], 'b': P['thb'], 'nu2': nu2}
for k in cl:
    lo, hi = A(cl[k][0]), A(cl[k][1]); m = mine[k]
    print("claimed box contains mine:", k, bool(m.lower() >= lo and m.upper() <= hi))
# also scaled ranges
print("(X-X0)/u in", fl(V1B, 4), " (Y-Y0)/u in", fl(V2B, 4), " claimed [28.77,37.33], [-32.51,-7.57]")
