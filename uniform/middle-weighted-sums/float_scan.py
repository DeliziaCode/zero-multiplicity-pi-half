"""Direct float64 evaluation of the zone-weighted middle row sum (Computation 'zone-weighted sums', Appendix B; a numerical
check, not used in the proof).
S(j,N) = sum_{k in [1,N-1], k != j} v_k F_jk / v_j,
F_jk = sin^2(phi_j) / (n sin^2(phi_k) |cos phi_j - cos phi_k|), phi_k = k pi/N, n = 4N^2/pi^2,
v_k = min(1, min(k,N-k)/L)^(5/4), L = ceil(sqrt(N-1)/2).

Modes:
  dense N0 N1 OUT      every N in [N0,N1], every j in [21, N-21]; stable formula
                       |cos phi_j - cos phi_k| = 2 sin((j+k)th) |sin((k-j)th)|, th = pi/(2N), sin(phi_k) via min(k,N-k).
  geo OUT N1 N2 ...    listed N; j <= N/2 only (S(N-j)=S(j) exactly, checked in dense mode);
                       |cos phi_j - cos phi_k| = 2 |s_k - s_j|, s_m = sin^2(m th) (no cancellation for j <= N/2,
                       relative loss <= (k+j)/|k-j| per term), k streamed in chunks.
Output: one JSON line per N: max S, argmax j, per-regime max (I: 21<=j<=L, II: L<j<=N/8, III: N/8<j<=N/2).
Usage: python3 float_scan.py dense N0 N1 OUT        python3 float_scan.py geo OUT N1 N2 ...        (see the modes above;
the note's runs: dense 1999 2150, dense 2151 2300, and geo with the N listed in output/geo.jsonl)
"""
import sys, json, math, time
import numpy as np

U_CLAIM = 0.16519


def Lof(N):
    L = math.isqrt(N - 1) // 2
    while 4 * L * L < N - 1:
        L += 1
    while L > 1 and 4 * (L - 1) * (L - 1) >= N - 1:
        L -= 1
    return L


def vweights(m, N, L):
    mm = np.minimum(m, N - m).astype(np.float64)
    return np.minimum(1.0, mm / L) ** 1.25


def regime(j, N, L):
    jj = min(j, N - j)
    if jj <= L:
        return "I"
    if 8 * jj <= N:
        return "II"
    return "III"


def dense_one(N):
    L = Lof(N)
    th = math.pi / (2 * N)
    n = 4.0 * N * N / math.pi ** 2
    k = np.arange(1, N, dtype=np.int64)
    mk = np.minimum(k, N - k)
    sphk = np.sin(mk * (math.pi / N))
    g = vweights(k, N, L) / (n * sphk ** 2)
    js = np.arange(21, N - 20, dtype=np.int64)
    S = np.empty(len(js))
    for b in range(0, len(js), 128):
        jb = js[b:b + 128]
        D = 2.0 * np.sin((jb[:, None] + k[None, :]) * th) * np.abs(np.sin((k[None, :] - jb[:, None]) * th))
        D[np.arange(len(jb)), jb - 1] = np.inf
        row = (1.0 / D) @ g
        mj = np.minimum(jb, N - jb)
        S[b:b + 128] = np.sin(mj * (math.pi / N)) ** 2 * row / vweights(jb, N, L)
    return js, S, L


def geo_one(N, js, chunk=8000):
    L = Lof(N)
    th = math.pi / (2 * N)
    n = 4.0 * N * N / math.pi ** 2
    js = np.asarray(sorted(set(int(x) for x in js if 21 <= x <= N // 2)), dtype=np.int64)
    sj = np.sin(js * th) ** 2
    acc = np.zeros(len(js))
    buf = np.empty((len(js), chunk))  # preallocated (streams k; memory independent of N)
    for k0 in range(1, N, chunk):
        k = np.arange(k0, min(N, k0 + chunk), dtype=np.int64)
        mk = np.minimum(k, N - k)
        g = vweights(k, N, L) / (n * np.sin(mk * (math.pi / N)) ** 2)
        sk = np.sin(k * th) ** 2
        M = buf[:, :len(k)]
        np.subtract(sk[None, :], sj[:, None], out=M)
        np.abs(M, out=M)
        inside = (js >= k0) & (js < k0 + len(k))
        rows = np.nonzero(inside)[0]
        M[rows, js[rows] - k0] = np.inf
        np.multiply(M, 2.0, out=M)
        np.reciprocal(M, out=M)
        acc += M @ g
    S = np.sin(js * (math.pi / N)) ** 2 * acc / vweights(js, N, L)
    return js, S, L


def summarize(N, js, S, L):
    out = {"N": N, "L": L, "nj": int(len(js))}
    i = int(np.argmax(S))
    out["max"] = float(S[i]); out["argj"] = int(js[i]); out["ratio_to_U"] = float(S[i] / U_CLAIM)
    for R in ("I", "II", "III"):
        sel = np.array([regime(int(j), N, L) == R for j in js])
        if sel.any():
            ii = int(np.argmax(np.where(sel, S, -1)))
            out["max_" + R] = float(S[ii]); out["argj_" + R] = int(js[ii])
    return out


def jgrid(N):
    L = Lof(N)
    s = set(range(21, 61))
    for c in (math.sqrt(N / 8), L, N / 8, N / 4, N / 2):
        for d in (-2, -1, 0, 1, 2):
            s.add(int(math.floor(c)) + d)
    for x in np.geomspace(21, N / 2, 400):
        s.add(int(round(x)))
    return [j for j in s if 21 <= j <= N // 2]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dense":
        N0, N1, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        with open(out, "w") as f:
            for N in range(N0, N1 + 1):
                js, S, L = dense_one(N)
                o = summarize(N, js, S, L)
                half = js <= N // 2
                Sh = dict(zip(js.tolist(), S.tolist()))
                o["sym_err"] = max(abs(Sh[j] - Sh[N - j]) for j in js[half].tolist())
                o["min"] = float(S.min())
                f.write(json.dumps(o) + "\n"); f.flush()
    elif mode == "geo":
        out = sys.argv[2]
        with open(out, "a") as f:
            for a in sys.argv[3:]:
                N = int(float(a))
                t = time.time()
                js, S, L = geo_one(N, jgrid(N))
                o = summarize(N, js, S, L)
                o["S_j21"] = float(S[0]); o["secs"] = round(time.time() - t, 1)
                o["first_js"] = [round(float(x), 7) for x in S[:8]]
                f.write(json.dumps(o) + "\n"); f.flush()
    elif mode == "point":
        N = int(sys.argv[2]); js = [int(x) for x in sys.argv[3:]]
        jsa, S, L = geo_one(N, js)
        for j, s in zip(jsa, S):
            print(N, int(j), repr(float(s)))
