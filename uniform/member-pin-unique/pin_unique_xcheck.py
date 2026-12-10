"""Second implementation for the uniqueness determinant (Computation 'the Jacobian of the pin equations', Appendix A).

Runs the Jacobian of pm_uniq.py (jac of (Ha, Hb) = (2 G1/u, 2 G2/u) in (v_X, v_Y), which equals 2 * d(G1,G2)/d(X,Y)) on the box
[29,37] x [-30,-10] and u in [0, 1/2000], and compares it entry by entry with pin_unique.py (entries times 2): the two enclosures
must overlap on every piece. Then a finite-difference test: pin_unique.jacobian against central differences (step 1e-12) of G1, G2
evaluated directly with arb's asin/atan/sin/cos at three points.
Usage: python3 pin_unique_xcheck.py NU       (the note's run: 50; imports ../member-pin-pm/pm_uniq.py)
Prints: first/last piece, the hull of the old determinant, OLD_DET_NONZERO_ALL, ENTRIES_OVERLAP_2x_NEW, FD lines, FD_AGREE.
"""
import sys, os
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'shared', 'lib'))
sys.path.insert(0, os.path.join(_here, '..', 'member-pin-pm'))
sys.path.insert(0, _here)
import pm_uniq as old
import pin_unique as new
from flint import arb
NU = int(sys.argv[1])
VX = new.hull(new.Q("29"), new.Q("37")); VY = new.hull(new.Q("-30"), new.Q("-10"))
tau = arb(0).union(arb(1)); allok = True; overlap = True; dets = None
for i in range(NU):
    u = old.urange(i, NU, ub="1/2000")
    P = old.params(u, tau, VX, VY)
    a, b, c, d = old.jac(P)
    det = old.imul(a, d) - old.imul(b, c)
    ok = det.upper() < 0 or det.lower() > 0; allok &= ok
    dets = det if dets is None else dets.union(det)
    m = new.jacobian(u, tau, VX, VY)[:4]
    for x, y in zip((a, b, c, d), m):
        if not x.overlaps(2 * y): overlap = False
    if i in (0, NU - 1):
        print("piece", i, "old M11", old.fl(a, 5), "M12", old.fl(b, 6), "M21", old.fl(c, 5), "M22", old.fl(d, 5), "det", old.fl(det, 5))
print("old HULL det", old.fl(dets, 5))
print("OLD_DET_NONZERO_ALL", allok)
print("ENTRIES_OVERLAP_2x_NEW", overlap)

# Finite-difference validation of pin_unique.jacobian at thin points: G1, G2 evaluated directly from the
# formulas of Lemma "the scaled system" with arb's asin/atan/sin/cos (no series), central differences with step 1e-12 in X, Y.
def G12(u, tau, X, Y):
    PI = arb.pi(); s = 1 / u
    sig = (PI * u / 2).sin(); n = 1 / (sig * sig) + tau
    a = s * 2 * (1 / n.sqrt()).asin() / PI; b = s * 2 * (3 / n).sqrt().asin() / PI
    e = b + Y * u / PI
    def H(p):
        z = PI * p * u
        return X / (PI * p * z.sinc()) + PI * p / 2 * (z / 2).sinc() / (z / 2).cos()
    def HU(p): return (u * H(p)).atan() / u
    def K(W):
        w = W * u * u
        return W * w.sinc() / (X + W * W * u * u / 2 * (w / 2).sinc() ** 2)
    G1 = PI / 2 * (a - 1) / u + PI / 2 * a + HU(e - a) - HU(e + a)
    G2 = PI / 2 * b * (1 + u) - K(Y).atan() - PI / 2 - u * HU(b + e)
    return G1, G2
fdok = True
for (us, ts, vx, vy) in (("1/2000", "1/3", 33, -20), ("1/100000", "1", 29, -10), ("1/5000", "0", 37, -30)):
    u = new.Q(us); t = new.Q(ts); PI = arb.pi()
    X0 = PI * PI / 2; Y0 = X0 * (PI * (arb(3).sqrt() - 1) / 2).tan()
    X = X0 + u * vx; Y = Y0 + u * vy; h = arb(10) ** -12
    J = new.jacobian(u, t, vx, vy)[:4]
    fx = [(p - m) / (2 * h) for p, m in zip(G12(u, t, X + h, Y), G12(u, t, X - h, Y))]
    fy = [(p - m) / (2 * h) for p, m in zip(G12(u, t, X, Y + h), G12(u, t, X, Y - h))]
    fd = (fx[0], fy[0], fx[1], fy[1])
    err = max(float((x - y.mid()).abs_upper()) for x, y in zip(J, fd))
    fdok &= err < 1e-9
    print("FD u=%s tau=%s v=(%d,%d): max |J - FD| = %.3e; J =" % (us, ts, vx, vy, err), [x.mid().str(10) for x in J])
print("FD_AGREE", fdok)
