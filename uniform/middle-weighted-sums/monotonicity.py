"""Constants of the proof of Lemma 'zone-weighted middle sums' (Computation 'zone-weighted sums', Appendix B): ball checks of the
constants in the written monotonicity / crude-bound arguments. python-flint, 128 bits. Prints 'OK' lines; asserts each inequality.
Usage: python3 monotonicity.py
  (1) crude bound for M(j), j >= 61:  j M(j) <= (ln j)/2 + C,  C = 1 + (8*2^(-1/4) + 3/4 + 2*gamma + 1/60 + 1/244)/4,
      M(61) <= ((ln 61)/2 + C)/61 < M(21);  sanity: direct ball sums M(j) (k <= 20000 + tail) below the bound at j = 61, 100, 400.
  (2) H_up(m) = ln m + gamma + 1/(2m):  H_up(1000)/2000 < H_up(999)/1999  (S_3b factor, regime II/III, N >= 2000 vs N = 1999).
  (3) ubar(j) = (ln j + c0 - 2)/(2j) decreasing for ln j > 3 - c0: exp(3 - c0) < 6.
  (4) regime-I corrections with Lc(N) = sqrt(N-1)/2 + 1 evaluated at N = 1999, 2000, 4000, 10^4, 10^6, 10^8 (decreasing, sanity).
"""
from flint import arb, ctx
ctx.prec = 128
pi = arb.pi(); gam = arb.const_euler(); c0 = arb.const_log2() + gam
def sinc(z): return arb(z).sinc()
def H_up(m): m = arb(m); return m.log() + gam + 1 / (2 * m)
def show(name, a, b):
    ok = arb(a) < arb(b); print(("OK  " if ok else "FAIL"), name, ":", arb(a).str(10), "<", arb(b).str(10), flush=True); assert ok
C = 1 + (8 * arb(2) ** arb('-0.25') + arb(3) / 4 + 2 * gam + arb(1) / 60 + arb(1) / 244) / 4
print("C =", C.str(10))
show("C <= 3.1632", C, arb('3.1632'))
crude = lambda j: (arb(j).log() / 2 + C) / j
show("crude M(61) <= 0.0856", crude(61), arb('0.0856'))
show("crude M(61) < M(21) lower end 0.12713", crude(61), arb('0.12713'))
K = 20000
for j in (61, 100, 400):
    s = arb(0)
    for k in range(1, K + 1):
        if k != j: s += arb(k) ** arb('-0.75') / abs(k * k - j * j)
    tail = (arb(4) / 7) * arb(K) ** arb('-1.75') / (1 - arb(j * j) / K ** 2)
    M = arb(j) ** arb('0.75') / 2 * (s + tail.union(arb(0)))
    show("M(%d) direct <= crude bound" % j, M, crude(j))
show("H_up(1000)/2000 < H_up(999)/1999", H_up(1000) / 2000, H_up(999) / 1999)
show("exp(3 - c0) < 6 (ubar decreasing for j >= 6)", (3 - c0).exp(), arb(6))
c3s = ((pi / 2) ** 3 - 1) / (pi / 2) ** 2
c2 = (1 / sinc(pi / 4) ** 2 - 1) / (pi / 4) ** 2
c4 = 1 / (2 * (1 - pi ** 2 / 32)); cS3 = c2 + c4 + c2 * c4 * (pi / 4) ** 2
for N in (1999, 2000, 4000, 10 ** 4, 10 ** 6, 10 ** 8):
    N = arb(N); Lc = (N - 1).sqrt() / 2 + 1
    rho1 = 1 / sinc(pi * Lc / N)
    E2 = c3s * pi ** 2 * Lc ** arb('1.25') * arb(21) ** arb('-0.25') * H_up(2 * Lc) / (4 * N ** 2)
    S3a = pi ** 2 / (8 * N ** 2) * (5 * Lc + cS3 * pi ** 2 * Lc ** 2 / (4 * N))
    S3b = pi ** 4 * Lc ** 2 * H_up(N / 2) / (2 * N ** 3)
    print("N=%s rho1=%s E2=%s S3a=%s S3b=%s" % (N.str(6), rho1.str(9), E2.str(5), S3a.str(5), S3b.str(5)), flush=True)
print("done")
