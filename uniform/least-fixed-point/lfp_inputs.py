#!/usr/bin/env python3
"""Inputs of the least-fixed-point system (Computation 'least fixed point in exact rational arithmetic', Appendix D), in the form that
Appendices B and C prove.

Reads data/inputs.json (collected inputs: NB neighbour-cell entries, FARQ125 = the lines 'FARQ j 1.25 F1' F2' F3'' of ../weighted-far-sums
(Computation 'weighted far sums of the left rows'), RFAR right far groups of the right layer rows, CRR rooms),
../right-residuals/output/rsub454.json (section first-order part of the right rows), ../centring/output/cent454.json, ../right-sliver/output/sliver.json
and the right layer-row output ../layer-right-rows/output/layer_right-2000-200-5000-16.txt, and writes output/lfp-inputs.json:
 (a) NB: every neighbour-cell entry max(|lo|,|hi|)(1+1e-9) + 1e-5.
 (b) end region F'_3 (left rows): the weighted-far-sums value is c * sum_p w_p E_j/l_p / 2000 with weight w_p = min(1,(p/22.35)^{5/4});
     new value  F3n_j = (2000/1998) * F3'_j * [ (26/15) + (1.8007 - 26/15) * (w_1/l_1)/SEq ]   (times 23^{5/4} in the system),
     i.e. factor 1.3*4/3 on the columns p >= 2 and 1.8007 on column c (p = 1), and the c-free bound divided by 1998 instead of 2000
     (the needed factor (L/23)^{5/4}/c is at most 1/1998 for every c >= 1998: an upper bound is needed).
 (c) right sliver F^sl_m from the sliver bound of Appendix B (scaled form at u* = 1/2000); the right residual
     crr = CRR_m(6 dec) + 5e-7 - (first_m(4 dec) - 5e-5) + sum_p 2 Th'_p U_mp (Th'_1 = printed box end + 5e-4) - (sliver_printed - half unit) + F^sl_new;
     the right centring bound 2 (P2(u*) c|delta_1| + P1_m (c|delta_2| + c|delta_3| + c|delta_4|)), P1_m = (F^left_m + 5e-5)/4000, is
     recomputed; its maximum over m is rounded up at three decimals (0.034 in the note).
 Outward repair of printed decimals: every input read from a 4-decimal print gets + 5e-5 (RB head, RB tail, F^left, RA); F'_1, F'_2 (8 decimals)
     + 5e-9, F'_3 (9 significant digits) * (1 + 1e-8); right rooms (6 decimals, lower bounds) - 1e-6; left CEN_j gets +1e-4 in the system.
Arithmetic: double precision with the stated outward repairs (the final check is in exact rational arithmetic in lfp.py).
Usage: python3 lfp_inputs.py        (default paths as above; optional arguments INPUTS_JSON RSUB_JSON CENT_JSON RENVR OUT replace them)
Prints: SEq and the end-region factor, the right-row crr values old/new, the centring bound per m, and the output path.
"""
import json, re, math, sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
A = lambda i, default: sys.argv[i] if len(sys.argv) > i else os.path.join(HERE, *default)
INP = A(1, ("data", "inputs.json"))
RSUB = A(2, ("..", "right-residuals", "output", "rsub454.json"))
CENT = A(3, ("..", "centring", "output", "cent454.json"))
RENVR = A(4, ("..", "layer-right-rows", "output", "layer_right-2000-200-5000-16.txt"))
OUT = A(5, ("output", "lfp-inputs.json"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
d = json.load(open(INP))
rs = json.load(open(RSUB))
sl = json.load(open(os.path.join(HERE, "..", "right-sliver", "output", "sliver.json")))
c4 = json.load(open(CENT))
up = lambda x: math.nextafter(x, math.inf)
out = {}
# (a) NB
out["NB"] = {k: max(abs(v[0]), abs(v[1])) * (1 + 1e-9) + 1e-5 for k, v in d["NB"].items()}
# (b) end region
Lmin = math.sqrt(1998) / 2
SEq = sum(min(1.0, (p / Lmin) ** 1.25) / (p * p if p <= 20 else (0.8105 * p * p - 1.004)) for p in range(1, 400000)) + 1.0 / (0.8105 * 399999)
w1 = min(1.0, (1 / Lmin) ** 1.25)
share1 = w1 / SEq * (1 + 1e-6)
fac = 26 / 15 + (1.8007 - 26 / 15) * share1
F3n = {}; F12 = {}
for j in range(1, 21):
    F1, F2, F3 = d["FARQ125"][str(j)]
    F12[j] = (F1 + 5e-9) + (F2 + 5e-9)
    F3n[j] = F3 * (1 + 1e-8) * (2000 / 1998) * fac * (1 + 1e-12)
out["F12"] = F12; out["F3n"] = F3n
print("(b) end region: SEq = %.8f, p=1 share of the weighted end sum = %.6f, factor (26/15 on p>=2, 1.8007 on p=1) = %.6f (old Lambda_f 1.33731); /1998 not /2000" % (SEq, share1, fac))
print("    F'_3 (c-free, before 23^{5/4}): j=1 %.4e -> %.4e ; j=20 %.4e -> %.4e (new includes the factor; old was multiplied by Lambda_f in the LFP)" % (d["FARQ125"]["1"][2], F3n[1], d["FARQ125"]["20"][2], F3n[20]))
# (c) right rows
rt = open(RENVR).read()
crr6 = {int(a): float(b) for a, b, c in re.findall(r"CRR (\d+) ([\d.]+) ([\d.]+)", rt)}
room6 = {int(a): float(c) for a, b, c in re.findall(r"CRR (\d+) ([\d.]+) ([\d.]+)", rt)}
first = {int(a): float(b) for a, b in re.findall(r"m=\s*(\d+) K_R<=[\d.]+\s+section first ([\d.]+)", rt)}
slold = {int(a): b for a, b in re.findall(r"m=\s*(\d+)  c r_m <= [\d.]+\s+\[.*?sliver ([\d.e+-]+), RA", rt)}
box = {int(a): float(c) for a, b, c in re.findall(r"(\d+):\[([\d.]+),([\d.]+)\]", [l for l in rt.split("\n") if l.startswith("right box")][0])}
Th = {p: min(box[p] + 5e-4 if p in box else 1e9, 2.0043 * p * p + 0.0052) for p in range(1, 21)}
cdel = [7.5194, 6.2751, 4.5702, 6.3816]          # Theorem C:thm:cent (b), rounded up
assert all(a <= b for a, b in zip(c4["cdel"], cdel))
crr = {}; cen = {}; RF = {}; rows = []
for m in range(1, 21):
    rb_h, rb_t, Fl, _, RA = [x + 5e-5 for x in (d["RFAR"][str(m)][1], d["RFAR"][str(m)][2], d["RFAR"][str(m)][3], 0.0, d["RFAR"][str(m)][5])]
    s_txt = slold[m]; mant, ex = s_txt.lower().split("e"); half = 0.5 * 10 ** (int(ex) - (len(mant.split(".")[1]) if "." in mant else 0))
    f454 = sum(2 * Th[p] * rs["U"]["%d,%d" % (m, p)] for p in range(1, 21))
    old454 = rs["crr454"][str(m)]
    Fsl = sl["Fsl"][str(m)]
    crr[m] = up((crr6[m] + 5e-7) - (first[m] - 5e-5) + f454 - (float(s_txt) - half) + Fsl)
    P1 = Fl / 4000
    cen[m] = up(2 * (sl["P2us"][str(m)] * cdel[0] + P1 * (cdel[1] + cdel[2] + cdel[3])))
    RF[m] = [rb_h, rb_t, Fl, Fsl, RA]
    rows.append((m, old454, crr[m], float(s_txt), Fsl, cen[m]))
CEN_R = max(cen.values())
CENC = math.ceil(CEN_R * 1000) / 1000
print("(c) right rows: c r'_m  earlier (rsub454) -> new ; sliver old -> new ; centring bound per m")
for m, a, b, s0, s1, ce in rows:
    print("    m=%2d  c r'_m %.4f -> %.4f   F^sl %.2e -> %.5f   c|cen| <= %.5f" % (m, a, b, s0, s1, ce))
print("    max_m centring bound = %.5f -> constant used %.3f (earlier version: 0.032)" % (CEN_R, CENC))
out["crr"] = crr; out["CENR"] = CENC; out["RF"] = RF
out["room_right"] = {m: room6[m] - 1e-6 for m in range(1, 21)}
# left: CEN_j (formed in lfp.py) + 1e-4
out["CEN_slack"] = 1e-4
json.dump(out, open(OUT, "w"), indent=0)
print("inputs %s, renvR %s; written %s" % (os.path.relpath(INP, HERE), os.path.relpath(RENVR, HERE), os.path.relpath(OUT, HERE)))
