"""Right residual table (Computation 'right residual table' of Appendix C; Theorem 'right layer rows').

Columns of the table of Appendix C for the right rows m = 1..20 (row c+1-m), every entry rounded up:
  1st order   = c r'_m(section) - (c r'_m of the right layer program - its first-order part), from output/rsub454.json (right_merge.py)
  2nd order, RB head, RB tail, F^left_m, F^RA_m   read unrounded from ../layer-right-rows/output/layer_right-2000-200-5000-16-dump.json
  F^sl_m      from ../right-sliver/output/sliver.json (bound P2 of Appendix B at u = 1/2000)
  c r'_m      = 'crr' of ../least-fixed-point/output/lfp-inputs.json (run lfp_inputs.py first), and c r'_m + CENR (right centring constant).
Arithmetic: double precision on the unrounded upper bounds of the layer program (its dump file), each printed entry rounded up
(never to nearest); the totals c r'_m are the unrounded values of lfp_inputs.py, rounded up once, so a printed total can be below
the sum of the printed parts.
Usage: python3 right_table.py        (prints the TeX rows of the table)
Prints: m & 1st order & 2nd order & RB head & RB tail & F^left & F^sl & F^RA & c r'_m & c r'_m + CENR.
"""
import json, re, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "output", "rsub454.json")))["crr454"]
g = json.load(open(os.path.join(HERE, "..", "least-fixed-point", "output", "lfp-inputs.json")))
sl = json.load(open(os.path.join(HERE, "..", "right-sliver", "output", "sliver.json")))["Fsl"]
dump = json.load(open(os.path.join(HERE, "..", "layer-right-rows", "output", "layer_right-2000-200-5000-16-dump.json")))["rows"]
up = lambda x, n=2: math.ceil(x * 10 ** n * (1 + 1e-12)) / 10 ** n
cen = g["CENR"]
for m in range(1, 21):
    r = dump[str(m)]
    crr, first, sec, rbh, rbt, lc, ra = r["tot"], r["first"], r["second"], r["head"], r["tail"], r["cP1"], r["cRA"]
    f454 = d[str(m)] - (crr - first) + 1e-4   # rsub454 mixes 6- and 4-decimal prints of the layer program: +1e-4 covers their rounding
    new = g["crr"][str(m)]
    print("%d & %.2f & %.2f & %.2f & %.2f & %.3f & %.4f & %.4f & %.2f & %.2f \\\\" % (m, up(f454), up(sec), up(rbh), up(rbt), up(lc, 3), up(sl[str(m)], 4), up(ra, 4), up(new), up(new + cen)))
