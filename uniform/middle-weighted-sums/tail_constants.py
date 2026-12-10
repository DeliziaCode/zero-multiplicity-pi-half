"""Tail constants of the proof of Lemma 'zone-weighted middle sums' (Appendix B), 2.584, 8.61 and 0.99, each as an explicit
inequality in ball arithmetic, and their tail contributions at N = 1999 (each contribution is nonincreasing in N).
  2.584: (4/3) kappa(1/2) <= 2.584  [m in (N/4, N/2], j <= N/8: m^2-j^2 >= (3/4) m^2, kappa(m/N) <= kappa(1/2)]
  8.61 : pi^4/(16 sin(pi/4)) <= 8.61 [m > N/2: T_m >= n/2, T_j <= j^2, T_m - T_j >= sin(pi/4) n (m-j)/N, n = 4N^2/pi^2,
          sum_{m} 1/(m-j) <= H_N <= 1 + ln N]
  0.99 : 1 - (4 L/N)^2 >= 0.99 for every N >= 1999 [regime I, m > N/4, j <= L; L/N <= (sqrt(N-1)/2+1)/N, decreasing]
Usage: python3 tail_constants.py
"""
from flint import arb, ctx
ctx.prec = 128
pi = arb.pi()
sinc = lambda z: arb(z).sinc()
kap12 = 1 / (sinc(pi / 4) ** 2 * sinc(pi / 2))
def show(name, a, b):
    ok = arb(a) < arb(b); print(("OK  " if ok else "FAIL"), name, arb(a).str(10), "<", arb(b).str(10)); assert ok
show("(4/3)kappa(1/2) <= 2.584", 4 * kap12 / 3, arb('2.584'))
show("pi^4/(16 sin(pi/4)) <= 8.61", pi ** 4 / (16 * (pi / 4).sin()), arb('8.61'))
N = arb(1999); Lc = arb(1998).sqrt() / 2 + 1
show("L/N <= 0.0127 at N=1999 (L <= sqrt(N-1)/2+1)", Lc / N, arb('0.0127'))
show("0.99 <= 1-(4L/N)^2", arb('0.99'), 1 - (4 * Lc / N) ** 2)
# contributions at N = 1999 (all of the form c j^2 / N^3 * polylog with j <= N/8, N/2 or j^{3/4}L^{5/4} <= L^2)
t4I = arb('1.938') / arb('0.99') * Lc ** 2 / (3 * (N / 4 - 1) ** 3) / 2
c2I = arb('8.61') * Lc ** 2 * (1 + N.log()) / N ** 3
tII = arb('0.5') * arb('2.584') * (N / 8) ** 2 / (3 * (N / 4 - 1) ** 3)
c2II = arb('8.61') * (N / 8) ** 2 * (1 + N.log()) / N ** 3
c2III = arb('8.61') * (N / 2) ** 2 * (1 + N.log()) / N ** 3
for nm, v in (("regime I  m in (N/4,N/2] (1.938/0.99)", t4I), ("regime I  m > N/2 (8.61)", c2I),
              ("regime II m in (N/4,N/2] (2.584)", tII), ("regime II m > N/2 (8.61)", c2II), ("regime III m > N/2 (8.61)", c2III)):
    print("  %-40s %s" % (nm, v.str(6)))
show("regime III tail <= 0.0100", c2III, arb('0.0100'))
