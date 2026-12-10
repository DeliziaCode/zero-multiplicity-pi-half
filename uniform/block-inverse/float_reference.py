"""Float reference for the block-inverse computation (Computation 'the 4x4 block', Appendix B): mpmath (40 digits) evaluation of the
20 x 20 section matrix N(c) of cell integrals at one concrete c (u = 1/(c+2), the member's nodes found by Newton iteration on the
closed form of Lemma 'closed form'), used only as the containment check of block_inverse.py. For c <= 40 it instead compares the
closed form with the product form of the Lagrange basis (printed 'CFcheck' lines) and exits.
Usage: python3 float_reference.py c [outdir]      (the note's runs: 999, 9999, 99999; writes ref-N-c<c>.pkl into outdir, default data/)
Prints the member parameters, one line per row of N, the 4 x 4 block and its inverse, and the row sums of |N^-1| times the entries.
"""
import sys, os, mpmath as M
from mpmath import mp, mpf, pi, sin, cos, atan2, sqrt, asin
mp.dps = 40
c = int(sys.argv[1]); s = c + 2; u = mpf(1) / s
m0 = 1 / sin(pi * u / 2) ** 2
n = int(M.ceil(m0)); tau = n - m0
X0 = pi ** 2 / 2; Y0 = X0 * M.tan(pi * (sqrt(3) - 1) / 2)
th = lambda t: 2 * asin(sqrt(t / n))
tt = lambda T: n * sin(T / 2) ** 2
tha, thb = th(1), th(3)
A = lambda p, r: atan2(sin(p), r - cos(p))
dA = lambda p, r: (r * cos(p) - 1) / (r * r - 2 * r * cos(p) + 1)
Phi = lambda T, e, h: (c + 3) * T / 2 + A(T - h, 1 + e) + A(T + h, 1 + e)
dPhi = lambda T, e, h: (c + 3) / mpf(2) + dA(T - h, 1 + e) + dA(T + h, 1 + e)
sol = M.findroot(lambda X, Y: (Phi(tha, X * u * u, thb + Y * u * u) - pi / 2, Phi(thb, X * u * u, thb + Y * u * u) - pi),
                 (X0 + 33 * u, Y0 - 20 * u), tol=1e-30)
X, Y = sol; eps = X * u * u; eta = thb + Y * u * u
print('c', c, 'tau', float(tau), 'X', float(X), 'Y', float(Y), "(X-X0)/u", float((X - X0) / u), "(Y-Y0)/u", float((Y - Y0) / u))
nodes = []
for k in range(1, (c if c <= 40 else 20) + 1):
    lo, hi = 0.0, 3.14159265358979
    f = lambda T: float(Phi(mpf(T), eps, eta)) * 2 - (k + 2) * 3.141592653589793
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < 0: lo = mid
        else: hi = mid
    T = M.findroot(lambda T: 2 * Phi(T, eps, eta) - (k + 2) * pi, mpf(lo), tol=1e-35)
    nodes.append(T)
xs = [tt(T) for T in nodes]
print('x1-3', float(xs[0] - 3), '(x1-3)/u', float((xs[0] - 3) / u), 'x2-4', float(xs[1] - 4), 'x20-400', float(xs[19] - 400))
D = lambda T: (eps ** 2 + 4 * (1 + eps) * sin((T - eta) / 2) ** 2) * (eps ** 2 + 4 * (1 + eps) * sin((T + eta) / 2) ** 2)
def Pj(j):
    T = nodes[j - 1]; x = xs[j - 1]
    return (-1) ** (j + 2) * n * sin(T) ** 2 * (x - 1) * (x - 3) / (4 * dPhi(T, eps, eta) * D(T))
P = {}
def Rcf(j, T):
    if j not in P: P[j] = Pj(j)
    t = tt(T)
    return P[j] * D(T) * sin(2 * Phi(T, eps, eta)) / (sin(T) * (t - 1) * (t - 3) * (t - xs[j - 1]))
def Rprod(j, t):
    r = mpf(1)
    for i in range(c):
        if i != j - 1: r *= (t - xs[i]) / (xs[j - 1] - xs[i])
    return r
if c <= 40:
    for j in (1, 2, 5):
        for T in (mpf('0.011'), mpf('0.0123') , mpf('0.05')):
            T = T * 2 / (c + 2) * 25
            print('CFcheck j', j, 'tt', float(tt(T)), float(Rcf(j, T)), float(Rprod(j, tt(T))))
        for tv in (mpf('3.3'), mpf('3.9'), mpf('4.4'), mpf('9.3'), mpf('16.5')):
            T = th(tv); print('CFcheck-cells j', j, 't', float(tv), float(Rcf(j, T)), float(Rprod(j, tv)))
    sys.exit()
def cell(j, k):
    lo, hi = (3, 4) if k == 1 else (k * k, k * k + 1)
    a, b = th(lo), th(hi)
    pts = [a]
    if k == 1:
        pts += [eta, nodes[0]] + [thb + mpf(m) * u * u for m in (60, 600, 6000, 60000)]
    else:
        pts += [nodes[k - 1]]
    pts = sorted(set(p for p in pts if a <= p <= b)) + [b]
    pts = sorted(set(pts))
    f = lambda T: Rcf(j, T) * n / 2 * sin(T)
    return M.quad(f, pts)
N = M.matrix(20, 20)
for j in range(1, 21):
    for k in range(1, 21):
        N[j - 1, k - 1] = cell(j, k)
    print('row', j, [float(N[j - 1, k]) for k in range(0, 6)], 'rowabs', float(sum(abs(N[j - 1, k] - (1 if k == j - 1 else 0)) for k in range(20))), flush=True)
N4 = N[0:4, 0:4]; Ni = N4 ** -1
print('N4', M.nstr(N4, 8)); print('Ninv', M.nstr(Ni, 8))
for i in range(4):
    print('row', i + 1, float(sum(sum(abs(Ni[i, jj]) * abs(N[jj, k]) for jj in range(4)) for k in range(4, 20))))
import pickle; pickle.dump([[str(N[i, j]) for j in range(20)] for i in range(20)], open(os.path.join(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'), 'ref-N-c%d.pkl' % c), 'wb'))
