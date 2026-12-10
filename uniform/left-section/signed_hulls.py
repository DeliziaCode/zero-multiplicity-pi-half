"""Signed hulls of the left-section entries (Computation 'sections' (b), Appendix B).
For every entry (j,k) of the 20 x 20 section: the hull over the 25 fine u-pieces of [0, 5e-4] of (coarse enclosure intersected with
fine enclosure, where a fine piece exists) minus delta_jk, outward rounded by one ulp (nextafter). Also checks that every signed
hull lies inside the upper bound Usec of output/Usec.json (prints the number of violations).
Usage: python3 signed_hulls.py piecesdir restrictdir out.json
  (the note's run: output/pieces/  output/  output/signed.json)
Prints the number of entries whose hull exceeds Usec and 'done'.
"""
import pickle, json, math, sys
from flint import arb, ctx
ctx.prec = 128
B = sys.argv[1].rstrip('/') + '/'   # directory of the section pieces
R = sys.argv[2].rstrip('/') + '/'   # directory holding Usec.json
def ball(t):
    (m, e), (rm, re_) = t
    return arb(m) * arb(2) ** e + arb(0, 1) * (arb(rm) * arb(2) ** re_)
coarse = [pickle.load(open(B + "coarse-c%d.pkl" % i, "rb")) for i in range(5)]
fine = [pickle.load(open(B + "fine-f%d.pkl" % i, "rb")) for i in range(25)]
out = {}
for j in range(1, 21):
    for k in range(1, 21):
        dl = 1 if j == k else 0
        lo, hi = math.inf, -math.inf
        for f in range(25):
            b = ball(coarse[f // 5][(j, k)]) - dl
            l, h = float(b.lower()), float(b.upper())
            if (j, k) in fine[f]:
                a = ball(fine[f][(j, k)]) - dl
                l = max(l, float(a.lower())); h = min(h, float(a.upper()))
            lo = min(lo, math.nextafter(l, -math.inf)); hi = max(hi, math.nextafter(h, math.inf))
        out["%d,%d" % (j, k)] = (lo, hi)
U = json.load(open(R + "Usec.json"))
bad = [(k, v, U[k]) for k, v in out.items() if max(abs(v[0]), abs(v[1])) > U[k] * (1 + 1e-9) + 1e-15]
print("entries whose signed hull exceeds Usec:", len(bad), bad[:5])
json.dump(out, open(sys.argv[3], "w"))
print("done")
