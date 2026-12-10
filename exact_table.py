#!/usr/bin/env python3
"""exact_table.py: the exact value of c_0(n) for every n in [LO, HI], each verdict with an exact rational certificate.

c_0(n) := max{c : some gamma: {0..n-1} -> [-1,1] with gamma(0) = 1 has sum_i gamma(i) Q(i) = 0 for every polynomial Q
of degree < c} (= kappa(n - 1) of the note).  c*(n) := max{c >= 0 : n sin^2(pi/(2(c+1))) >= 1}.

For each n the program tests c = c*(n)+1, c*(n), c*(n)-1, ... until it finds a feasible c.  Every verdict carries an
exact certificate, checked in exact rational arithmetic:
 - feasible: a rational gamma (a vertex of the linear program found by HiGHS, its basic part re-solved exactly in
   Fractions; the bounds |gamma(i)| <= 1, gamma(0) = 1 and all c equations are checked exactly in the integer basis
   C(i, j), j < c);
 - infeasible: a rational polynomial Q (Chebyshev coefficients from HiGHS, rationalised) with Q(0) > sum_{i>=1} |Q(i)|,
   checked exactly (then sum_i gamma(i) Q(i) >= Q(0) - sum_{i>=1} |Q(i)| > 0 for every admissible gamma).
Floating-point LPs use the Chebyshev basis T_j(y), y = 1 - 2i/(n-1) (the same polynomial space).  A verdict without an
exact certificate is reported as 'UNDECIDED' (never silently).

Usage:  python3 exact_table.py LO HI [OUT.json]
Output: one JSON object per n with n, cstar, c0, the verdict per tested c and n sin^2(pi/(2(c*+1))).
"""
import sys, json, math, os
from fractions import Fraction as F
import numpy as np
import highspy

OUT = "."


def cstar(n):
    c = 0
    while n * math.sin(math.pi / (2 * (c + 2))) ** 2 >= 1 - 1e-12:
        c += 1
    # exact tie cases n sin^2 = 1 only for (c, n) = (1, 2), (2, 4); float tolerance above handles them; verify:
    for cc in (c, c + 1):
        v = n * math.sin(math.pi / (2 * (cc + 1))) ** 2
        assert abs(v - 1) > 1e-9 or (cc, n) in ((1, 2), (2, 4)), (n, cc, v)
    return c


def cheb_matrix(n, c):
    y = 1 - 2 * np.arange(n) / max(n - 1, 1)
    T = np.zeros((c, n))
    if c > 0:
        T[0] = 1
    if c > 1:
        T[1] = y
    for j in range(2, c):
        T[j] = 2 * y * T[j - 1] - T[j - 2]
    return T


def solve_lp(c_obj, A_ub, b_ub, A_eq, b_eq, lb, ub):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("solver", "simplex")
    inf = highspy.kHighsInf
    nv = len(c_obj)
    lp = highspy.HighsLp()
    lp.num_col_ = nv
    rows = []
    lo_r, hi_r = [], []
    if A_ub is not None:
        for r, b in zip(A_ub, b_ub):
            rows.append(r); lo_r.append(-inf); hi_r.append(b)
    if A_eq is not None:
        for r, b in zip(A_eq, b_eq):
            rows.append(r); lo_r.append(b); hi_r.append(b)
    A = np.array(rows)
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.array(c_obj, dtype=float)
    lp.col_lower_ = np.array(lb, dtype=float)
    lp.col_upper_ = np.array(ub, dtype=float)
    lp.row_lower_ = np.array(lo_r, dtype=float)
    lp.row_upper_ = np.array(hi_r, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    starts, idx, vals = [0], [], []
    for j in range(nv):
        nz = np.nonzero(A[:, j])[0]
        idx.extend(nz.tolist()); vals.extend(A[nz, j].tolist()); starts.append(len(idx))
    lp.a_matrix_.start_ = np.array(starts); lp.a_matrix_.index_ = np.array(idx); lp.a_matrix_.value_ = np.array(vals)
    h.passModel(lp)
    h.run()
    st = h.getModelStatus()
    sol = h.getSolution()
    return h.modelStatusToString(st), np.array(sol.col_value)


def binom_rows(n, c):
    return [[math.comb(i, j) for i in range(n)] for j in range(c)]


def exact_gamma(n, c, g):
    """g: float gamma (length n, g[0]=1). Fix |g|~1 entries to sign, re-solve the rest exactly."""
    B = binom_rows(n, c)
    free = [i for i in range(1, n) if abs(abs(g[i]) - 1) > 1e-7]
    fixed = {0: F(1)}
    for i in range(1, n):
        if i not in free:
            fixed[i] = F(1 if g[i] > 0 else -1)
    # rows: sum_{i in free} B[j][i] x_i = - sum_{i fixed} B[j][i] gamma_i
    M = [[F(B[j][i]) for i in free] + [-sum(B[j][i] * v for i, v in fixed.items())] for j in range(c)]
    # Gaussian elimination
    nf = len(free)
    piv_cols, r = [], 0
    for col in range(nf):
        p = next((k for k in range(r, c) if M[k][col] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][col]
        M[r] = [v * inv for v in M[r]]
        for k in range(c):
            if k != r and M[k][col] != 0:
                f = M[k][col]
                M[k] = [a - f * b for a, b in zip(M[k], M[r])]
        piv_cols.append(col); r += 1
        if r == c:
            break
    for k in range(r, c):
        if M[k][-1] != 0:
            return None, "inconsistent"
    x = [F(0)] * nf
    # non-pivot free columns: set to their float value rationalised (keeps feasibility only if consistent) -> use 0? use float
    nonpiv = [col for col in range(nf) if col not in piv_cols]
    for col in nonpiv:
        x[col] = F(g[free[col]]).limit_denominator(10 ** 6)
    for k, col in enumerate(piv_cols):
        x[col] = M[k][-1] - sum(M[k][cc] * x[cc] for cc in nonpiv)
    gam = [F(0)] * n
    for i, v in fixed.items():
        gam[i] = v
    for col, i in enumerate(free):
        gam[i] = x[col]
    if gam[0] != 1 or any(abs(v) > 1 for v in gam):
        return None, "bounds"
    for j in range(c):
        if sum(B[j][i] * gam[i] for i in range(n)) != 0:
            return None, "eq"
    return gam, "ok"


def cheb_exact_vals(n, c, coef):
    """exact Q(i) = sum_j coef[j] T_j(y_i), y_i = 1 - 2i/(n-1)."""
    vals = []
    for i in range(n):
        y = 1 - F(2 * i, n - 1)
        t0, t1 = F(1), y
        s = coef[0] * t0 + (coef[1] * t1 if c > 1 else 0)
        for j in range(2, c):
            t0, t1 = t1, 2 * y * t1 - t0
            s += coef[j] * t1
        vals.append(s)
    return vals


def farkas(n, c):
    """max Q(0) s.t. sum_{i>=1} |Q(i)| <= 1; variables coef (c, free) and u_i >= |Q(i)| (n-1)."""
    T = cheb_matrix(n, c)
    nv = c + (n - 1)
    obj = np.zeros(nv); obj[:c] = -T[:, 0]
    A_ub, b_ub = [], []
    for i in range(1, n):
        r1 = np.zeros(nv); r1[:c] = T[:, i]; r1[c + i - 1] = -1; A_ub.append(r1); b_ub.append(0)
        r2 = np.zeros(nv); r2[:c] = -T[:, i]; r2[c + i - 1] = -1; A_ub.append(r2); b_ub.append(0)
    r = np.zeros(nv); r[c:] = 1; A_ub.append(r); b_ub.append(1)
    lb = [-1e6] * c + [0] * (n - 1)
    ub = [1e6] * c + [1e6] * (n - 1)
    st, x = solve_lp(obj, A_ub, b_ub, None, None, lb, ub)
    coef = [F(float(v)) for v in x[:c]]
    vals = cheb_exact_vals(n, c, coef)
    q0, rest = vals[0], sum(abs(v) for v in vals[1:])
    return q0 > rest, float(q0 / rest) if rest else float("inf"), st


def feasible(n, c):
    T = cheb_matrix(n, c)
    obj = np.zeros(n)
    lb = [1] + [-1] * (n - 1)
    ub = [1] * n
    st, g = solve_lp(obj, None, None, T, np.zeros(c), lb, ub)
    if st != "Optimal":
        return False, st
    gam, why = exact_gamma(n, c, g)
    if gam is None:
        return None, "exact-fail:" + why
    return True, gam


def run(LO, HI, outfile):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for n in range(LO, HI + 1):
        cs = cstar(n)
        res = {"n": n, "cstar": cs, "tests": {}}
        # c*+1 is infeasible by the upper bound of the note; certify it exactly
        ok, ratio, st = farkas(n, cs + 1)
        res["tests"][cs + 1] = ["infeasible-certified" if ok else "UNDECIDED", ratio]
        c = cs
        c0 = None
        while c >= 1:
            f, info = feasible(n, c)
            if f is True:
                res["tests"][c] = ["feasible-certified"]
                c0 = c
                break
            ok, ratio, st2 = farkas(n, c)
            res["tests"][c] = ["infeasible-certified" if ok else f"UNDECIDED({info})", ratio]
            if not ok:
                break
            c -= 1
        if c == 0:
            c0 = 0
        res["c0"] = c0
        res["margin_cstar"] = n * math.sin(math.pi / (2 * (cs + 1))) ** 2
        rows.append(res)
        flag = "" if c0 == cs else ("  <-- c0 = c*-1" if c0 == cs - 1 else "  <-- OTHER")
        print(f"n={n} c*={cs} c0={c0} n sin^2(pi/(2(c*+1)))={res['margin_cstar']:.5f} tests={res['tests']}{flag}", flush=True)
    with open(outfile, "w") as f:
        json.dump(rows, f, default=str)


if __name__ == "__main__":
    LO, HI = int(sys.argv[1]), int(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(OUT, f"thresh-{LO}-{HI}.json")
    run(LO, HI, out)
