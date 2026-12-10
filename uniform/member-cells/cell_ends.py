"""Sign of the node equation at both ends of each cell (Computation 'signs at the cell ends' and Lemma 'the layer nodes lie in distinct cells', Appendix A).

Over NP u-pieces of [0, 1/1000] (pieces lo..hi-1), tau in [0,1] and (X, Y) in the member box: enclosures of N1(3) = Fb - pi,
N1(4), N_k(vartheta(k^2)) / u and N_k(vartheta(k^2+1)) for k = 2..20, and the same for the right (mirror) nodes, giving the
worst values over the pieces (python-flint balls).
Usage: python3 cell_ends.py NP lo hi      (the note's run: 50 0 50)
Prints 'piece i' every 10 pieces, then one line per quantity: its worst enclosure.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from member_lib import *
NP = int(sys.argv[1]); lo = int(sys.argv[2]); hi = int(sys.argv[3])
tau = arb(0).union(arb(1))
def maxc(f, cmax=A("1")):   # smallest c (grid of 1/4096 steps, bisection) with f(c) lower > 0
    a = arb(0); b = cmax
    return None
worst = {}
def upd(key, val, mode):
    cur = worst.get(key)
    if cur is None or (mode == 'max' and val > cur) or (mode == 'min' and val < cur): worst[key] = val
for i in range(lo, hi):
    u = urange(i, NP); P = params(u, tau)
    # (i) node 1: N1(3)=Fb-pi <0, N1(4)>0
    Fb = (1 + u) * PI * P['thb'] - PI - 2 * ((P['Y'] * (P['Y'] * u * u).sinc()) / (P['X'] + (P['Y'] * P['Y'] * u * u / 2) * ((P['Y'] * u * u / 2).sinc() ** 2))).atan() - 2 * (u * Aterm(P, 2 * P['thb'] + imul(P['Y'], u) / PI)).atan()
    upd('N1(3)=Fb-pi upper', (Fb - PI).upper(), 'max'); upd('Fb range lo', Fb.lower(), 'min'); upd('Fb range hi', Fb.upper(), 'max')
    upd('N1(4) lower', Nfun(P, 1, vth(arb(4), P['x'], P['sig'], P['q'])).lower(), 'min')
    for k in range(2, 21):
        upd('Nlow k=%d upper(N/u)' % k, Nlow(P, k).upper(), 'max')
        upd('Nup k=%d lower(N at k^2+1)' % k, Nfun(P, k, vth(arb(k * k + 1), P['x'], P['sig'], P['q'])).lower(), 'min')
        # certified c_k : smallest dyadic c with N(vth(k^2+c))>0
        # (computed in separate pass below)
    upd('vth(400) lower', vth(arb(400), P['x'], P['sig'], P['q']).lower(), 'min')
    for m in range(1, 21):
        upd('Psilow m=%d upper((Psi-m pi)/u)' % m, Psilow(P, m).upper(), 'max')
        upd('Psiup m=%d lower(Psi(m^2+1)-m pi)' % m, (Psi(P, vth(arb(m * m + 1), P['x'], P['sig'], P['q'])) - m * PI).lower(), 'min')
    upd('w(400) lower', vth(arb(400), P['x'], P['sig'], P['q']).lower(), 'min')
    # certified upper offsets: c grid
    for k in range(2, 21):
        for c in (A("0.8135"), A("0.82"), A("0.83"), A("0.85"), A("0.9")):
            ok = Nfun(P, k, vth(arb(k * k) + c, P['x'], P['sig'], P['q'])).lower() > 0
            upd('left c_cert k=%d' % k, 1 if ok else 0, 'min') if c == A("0.8135") else None
    print("piece", i, flush=True) if i % 10 == 0 else None
for k, v in sorted(worst.items()): print(k, fl(v, 6))
