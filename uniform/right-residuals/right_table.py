"""Right residual table (Computation 'right residual table' of Appendix C; Theorem 'right layer rows').

Columns of the table of Appendix C for the right rows m = 1..20 (row c+1-m), every entry rounded up:
  1st order   = c r'_m(section) - (c r'_m of the right layer program - its first-order part), from output/rsub454.json (right_merge.py)
  2nd order, RB head, RB tail, F^left_m, F^RA_m   read from ../layer-right-rows/output/layer_right-2000-200-5000-16.txt
  F^sl_m      from ../right-sliver/output/sliver.json (bound P2 of Appendix B at u = 1/2000)
  c r'_m      = 'crr' of ../least-fixed-point/output/lfp-inputs.json (run lfp_inputs.py first), and c r'_m + CENR (right centring constant).
Arithmetic: double precision on printed upper bounds; the printed decimals of the layer program are rounded up as printed (lfp_inputs.py adds half a unit of the last printed digit where an input of the fixed-point system).
Usage: python3 right_table.py        (prints the TeX rows of the table)
Prints: m & 1st order & 2nd order & RB head & RB tail & F^left & F^sl & F^RA & c r'_m & c r'_m + CENR.
"""
import json, re, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "output", "rsub454.json")))["crr454"]
g = json.load(open(os.path.join(HERE, "..", "least-fixed-point", "output", "lfp-inputs.json")))
sl = json.load(open(os.path.join(HERE, "..", "right-sliver", "output", "sliver.json")))["Fsl"]
rl = open(os.path.join(HERE, "..", "layer-right-rows", "output", "layer_right-2000-200-5000-16.txt")).read()
rows = re.findall(r"m=\s*(\d+)\s+c r_m <= ([\d.]+)\s+\[section first-order ([\d.]+), second-order ([\d.]+); RB head ([\d.]+), RB tail ([\d.]+); left cols 2..20 ([\d.e+-]+), sliver ([\d.e+-]+), RA ([\d.e+-]+)\]", rl)
up = lambda x, n=2: math.ceil(x * 10 ** n - 1e-9) / 10 ** n
cen = g["CENR"]
for r in rows:
    m = int(r[0]); crr, first, sec, rbh, rbt, lc, _sl, ra = map(float, r[1:])
    f454 = d[str(m)] - (crr - first)
    new = g["crr"][str(m)]
    print("%d & %.2f & %.2f & %.2f & %.2f & %.3f & %.4f & %.4f & %.2f & %.2f \\\\" % (m, up(f454), up(sec), up(rbh), up(rbt), up(lc, 3), up(sl[str(m)], 4), up(ra, 4), up(new), up(new + cen)))
