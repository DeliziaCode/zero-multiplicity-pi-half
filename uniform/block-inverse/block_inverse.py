"""Block inverse (Computation 'the 4x4 block', Appendix B): assemble the section pieces (coarse: 10 u-intervals of width 1e-4, all
20 x 20 entries; fine: 50 u-intervals of width 2e-5, rows 1..4 x cells 1..4 and the diagonal entries; see section_pieces.py) and,
on each of the 50 fine u-intervals, with the coarse and fine enclosures of each entry intersected:
  - the interval-matrix inverse N^-1 of the 4 x 4 block N (python-flint ball matrix, 128 bits; success proves invertibility),
  - the row sums of |N^-1| times the entries I_jk (rows 1..4, columns 5..20), and the threshold quantity row sum + sum_j |N^-1_ij| B_j
    with B = (0.00241, 0.00411, 0.00392, 0.00601),
  - the maximal row sum of |I - identity| over rows 5..20,
and takes entrywise maxima over the intervals, rounded up to 5 decimals. Containment check: at c = 999, 9999, 99999 the float
reference entries (data/ref-N-c<c>.pkl, produced by float_reference.py) and the inverse of their 4 x 4 block lie inside the enclosures.
Usage: python3 block_inverse.py [piecesdir [refdir]]      (default: ../left-section/output/pieces and data)
Prints the containment lines, the certified bounds on |N^-1| entries, row sums, thresholds, and the maximal row sum (rows 5..20).
"""
import sys, pickle, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
from flint import arb, arb_mat, ctx
ctx.prec = 128
def mk(e):
    (m, ex), (rm, rex) = e
    return arb(m) * (arb(2) ** ex) + (arb(rm) * (arb(2) ** rex)).upper() * arb(-1).union(arb(1))
D = sys.argv[1].rstrip('/') + '/' if len(sys.argv) > 1 else os.path.join(HERE, '..', 'left-section', 'output', 'pieces') + '/'
REFD = sys.argv[2].rstrip('/') + '/' if len(sys.argv) > 2 else os.path.join(HERE, 'data') + '/'
coarse = [pickle.load(open(D + 'coarse-c%d.pkl' % m, 'rb')) for m in range(10)]
B = [0.00241, 0.00411, 0.00392, 0.00601]
up = lambda x: float(x.upper())
def rnd(x): return math.ceil(x * 1e5) / 1e5          # outward (upward) rounding to 5 decimals
refs = {}
for c, u in ((999, 1 / 1001), (9999, 1e-4), (99999, 1e-5)):
    refs[c] = (u, pickle.load(open(REFD + 'ref-N-c%d.pkl' % c, 'rb')))
worst = dict(Ninv=[[0] * 4 for _ in range(4)], rs=[0] * 4, thr=[0] * 4, rows=0, rowsarg=None)
bad = 0; nint = 0; contain = {c: [0, 0] for c in refs}
for i in range(50):
    f = pickle.load(open(D + 'fine-f%d.pkl' % i, 'rb'))
    cm = coarse[i // 5]
    I = [[None] * 20 for _ in range(20)]
    for (j, k), e in cm.items(): I[j - 1][k - 1] = mk(e)
    for (j, k), e in f.items():
        x = mk(e); y = I[j - 1][k - 1].intersection(x) if I[j - 1][k - 1] is not None else x
        if not y.is_finite() or y.upper() < y.lower():
            print('DISJOINT fine/coarse', i, j, k); bad += 1; y = x
        I[j - 1][k - 1] = y
    assert all(I[j][k] is not None for j in range(20) for k in range(20))
    rows = []
    for j in range(4, 20):
        s = sum((abs(I[j][k] - (1 if k == j else 0)).abs_upper() for k in range(20)), arb(0))
        rows.append(up(s))
    N = arb_mat([[I[j][k] for k in range(4)] for j in range(4)])
    try: Ni = N.inv()
    except Exception as e: print('INVERSE FAILED interval', i, e); bad += 1; continue
    Nu = [[up(Ni[a, b].abs_upper()) for b in range(4)] for a in range(4)]
    rs = []
    for a in range(4):
        s = arb(0)
        for k in range(4, 20):
            for j in range(4): s += Ni[a, j].abs_upper() * I[j][k].abs_upper()
        rs.append(up(s))
    thr = [rs[a] + sum(Nu[a][b] * B[b] for b in range(4)) for a in range(4)]
    for a in range(4):
        worst['rs'][a] = max(worst['rs'][a], rs[a]); worst['thr'][a] = max(worst['thr'][a], thr[a])
        for b in range(4): worst['Ninv'][a][b] = max(worst['Ninv'][a][b], Nu[a][b])
    if max(rows) > worst['rows']: worst['rows'] = max(rows); worst['rowsarg'] = (i, rows.index(max(rows)) + 5)
    nint += 1
    for c, (u, ref) in refs.items():
        if i / 50000 - 1e-15 <= u <= (i + 1) / 50000 + 1e-15:
            contain[c][0] += 1
            out = [(j + 1, k + 1) for j in range(20) for k in range(20) if not (I[j][k].lower() <= arb(ref[j][k]) <= I[j][k].upper())]
            # inverse / row sums containment
            Nf = arb_mat([[arb(ref[j][k]) for k in range(4)] for j in range(4)]).inv()
            okinv = all(Ni[a, b].lower() <= Nf[a, b] <= Ni[a, b].upper() for a in range(4) for b in range(4))
            fr = [sum(abs(float(Nf[a, j])) * abs(float(arb(ref[j][k]))) for k in range(4, 20) for j in range(4)) for a in range(4)]
            frows = [sum(abs(float(arb(ref[j][k])) - (1 if k == j else 0)) for k in range(20)) for j in range(4, 20)]
            print('float c=%d (interval %d): entries outside=%s, N^-1 inside=%s, float rowsums1-4=%s <= %s, rows5-20 max float %.5f <= %.5f' % (
                c, i, out, okinv, [round(x, 5) for x in fr], [round(x, 5) for x in rs], max(frows), max(rows)))
            if out or not okinv: contain[c][1] += 1
print('intervals', nint, 'problems', bad)
print('certified |N^-1| entrywise upper bounds (max over intervals):')
for a in range(4): print('  ', [rnd(x) for x in worst['Ninv'][a]])
print('claimed:  [[3.02,1.27,.28,.09],[1.37,1.39,.20,.06],[.33,.28,1.04,.06],[.25,.20,.13,1.03]]')
print('certified row sums M\' rows 1-4:', [rnd(x) for x in worst['rs']], ' claimed 0.0962 0.0685 0.0493 0.0847')
print('threshold quantity rows 1-4 (rowsum + sum_j |Ninv_ij| B_j) < 1 :', [rnd(x) for x in worst['thr']])
print('certified max row sum rows 5-20:', rnd(worst['rows']), 'at (interval,row)', worst['rowsarg'], ' claimed 0.3989; needed < 0.82341')
print('containment problems', contain)
