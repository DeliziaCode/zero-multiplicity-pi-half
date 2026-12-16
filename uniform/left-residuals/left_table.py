"""Left residual table (Computation 'left residual table' of Appendix C; Theorem 'left layer rows').

Combines the output of the left layer-row program (../layer-left-rows/output/layer_left-2000-450-16.txt: second order, far parts, c r_j with
the first-order part from the limit tables) with the first-order part recomputed from the section enclosures U_jk (data/U454.json: max over
the u-pieces of |I_jk - delta_jk|, one outward-rounded double per entry):
  first-order  = sum_{k<=20} 2 Th_k U_jk,   Th_1 = 14.6553, Th_k = 2.0043 k^2 + E(k) (k >= 2),  E(p) = 4.0386/(1 - 3.01232/p^2),
  c r_j        = (c r_j of the layer program - its first-order part) + first-order,
  c|cen_j|     = 2 sum_{k<=4} U_jk c|delta_k|   (rows j >= 5; c|delta_k| from ../centring/output/cent454.json), and c(r_j + |cen_j|).
Arithmetic: double precision on the unrounded upper bounds of the layer program (its dump file, ../layer-left-rows/output/layer_left-2000-450-16-dump.json);
every table entry rounded up at two decimals (never to nearest).
Usage: python3 left_table.py        (writes nothing; prints the TeX rows of the table of Appendix C)
Prints: per row j: j & 1st order & 2nd order & F^cell & F^tail & F^end & c r_j & c|cen_j| & c(r_j+|cen_j|).
"""
import json, re, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
U4 = {tuple(int(x) for x in k.split(",")): v for k, v in json.load(open(os.path.join(HERE, "data", "U454.json"))).items()}
E2 = lambda p: 4.0386 / (1 - 3.01232 / (p * p))
Th = {1: 14.6553}; Th.update({k: 2.0043 * k * k + E2(k) for k in range(2, 21)})
rl = open(os.path.join(HERE, "..", "layer-left-rows", "output", "layer_left-2000-450-16.txt")).read()
rows = re.findall(r"j=\s*(\d+) K<=[\d.]+\s+c r_j <= ([\d.]+)\s+\[section first-order ([\d.]+), second-order ([\d.]+); far: cells 21..450 ([\d.]+), tail ([\d.]+), end ([\d.e+-]+)\]", rl)
cdel = json.load(open(os.path.join(HERE, "..", "centring", "output", "cent454.json")))["cdel"]
up=lambda x: math.ceil(x*100*(1+1e-12))/100
dump=json.load(open(os.path.join(HERE, "..", "layer-left-rows", "output", "layer_left-2000-450-16-dump.json")))["rows"]
lines=[]
for r in rows:
    j=int(r[0]); dj=dump[str(j)]
    crj,first,sec,far,tail,end=dj["tot"],dj["first"],dj["second"],dj["F1"],dj["F2"],dj["F3"]
    f454=sum(2*Th[k]*U4[(j,k)] for k in range(1,21))
    rest=crj-first
    cr=rest+f454
    if j>=5:
        cen=2*sum(U4[(j,k)]*cdel[k-1] for k in range(1,5))
        tail_s="%.2f & %.2f"%(up(cen),up(cr+cen))
    else: tail_s="-- & --"
    lines.append("%d & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %s \\\\"%(j,up(f454),up(sec),up(far),up(tail),up(end),up(cr),tail_s))
print("\n".join(lines))
