"""Section pieces (Computation 'sections', Appendix B): run the cell-integral engine of section_lib.py on u-intervals and
store the enclosures as pickles.
  coarse m0 m1 : intervals [m/10000, (m+1)/10000], all 20 rows x 20 cells       -> coarse-c<m>.pkl   (m = 0..9)
  fine  i0 i1  : intervals [i/50000, (i+1)/50000], rows 1..4 in cells 1..4 and the diagonal entry of each other cell
                 -> fine-f<i>.pkl   (i = 0..49)
for tau in [0,1] and (X,Y) in the box X in [28.77, 37.33], Y in [-32.51, -7.57] (scaled offsets of the member box), tolerance 3e-4,
depth 9. Each pickle is a dict (j,k) -> ((mid mantissa, exp), (rad mantissa, exp)) (a ball). Existing files are skipped.
Usage: python3 section_pieces.py coarse|fine i0 i1 [outdir]      (default outdir: output/pieces next to this script;
the note's runs: coarse 0 10 and fine 0 50; one interval takes 12-80 s)
Prints one line per finished interval.
"""
import sys, time, pickle, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from section_lib import *
from fractions import Fraction
from flint import arb
mode, i0, i1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(HERE, 'output', 'pieces')
os.makedirs(OUT, exist_ok=True)
A = lambda f: arb(f.numerator) / f.denominator
def enc(x): return (x.mid().man_exp(), x.rad().man_exp())
for i in range(i0, i1):
    fn = os.path.join(OUT, '%s-%s%d.pkl' % (mode, 'f' if mode == 'fine' else 'c', i))
    if os.path.exists(fn): continue
    den = 50000 if mode == 'fine' else 10000
    u = hull(A(Fraction(i, den)), A(Fraction(i + 1, den)))
    C = Ctx(u, hull(0, 1), hull(arb('28.77'), arb('37.33')), hull(arb('-32.51'), arb('-7.57')))
    out = {}; t0 = time.time()
    for k in range(1, 21):
        rows = list(range(1, 21)) if mode == 'coarse' else (list(range(1, 5)) if k <= 4 else [k])
        res, n = cell_rows(C, k, rows, TOL=3e-4, depth=9)
        for j, x in res.items(): out[(j, k)] = enc(x)
    pickle.dump(out, open(fn, 'wb'))
    print(mode, i, '%.1fs' % (time.time() - t0), flush=True)
