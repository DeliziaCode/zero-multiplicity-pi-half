# zero-multiplicity-pi-half

Programs and certificate files for the note *The largest order of a zero at 1 of a polynomial with constant term 1
and coefficients bounded by 1 is (π/2)√N + O(1)*.

For an integer n ≥ 2 let c₀(n) be the largest c such that some polynomial of degree at most n − 1 with constant
term 1 and all coefficients of modulus at most 1 has a zero of order c at 1, and let
c\*(n) = max{c ≥ 0 : n sin²(π/(2(c+1))) ≥ 1}. The note proves c\*(n) − 1 ≤ c₀(n) ≤ c\*(n) for every n ≥ 2.
The upper bound is proved by hand. The lower bound is proved by hand for every c ≥ 1998 with the help of
the enclosures in `uniform/`, and by the certificates in `data/` for smaller c. Appendix E of the note lists every
program by its name and says what it verifies.

## Layout

| Path | What it is |
|---|---|
| `exact_table.py` | Decides c₀(n) for 2 ≤ n ≤ 200 with a linear program whose verdict is re-checked in exact rational arithmetic (a rational feasible point, or a rational polynomial certifying infeasibility). Section 5 (i) of the note. |
| `data/exact-table/n0002-0200.json` | Its output. |
| `certify_box.py` | For 19 ≤ c ≤ 1997, at n = n_{c+1}: constructs the pinned member, encloses its nodes, the cell integrals and the residual in ball arithmetic (python-flint, 128 bits), and checks the hypotheses of the box theorem (Theorem 4.3 of the note) in exact integer arithmetic. Section 5 (ii). |
| `data/certificates/c*.jsonl` | One record per c (1979 records): n, the member's parameters r − 1 and η to 20 digits, the verdict, the block size K and the margins. The nodes, centre and radii are recomputed deterministically by `certify_box.py`. |
| `uniform/<name>/` | One folder per computation of Appendices A–D (the case c ≥ 1998): the program, its input files and its recorded output. `uniform/INDEX.md` gives the command line of each; `uniform/TESTS.md` records the re-runs. |

## Running

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python exact_table.py                       # n = 2..200, minutes
.venv/bin/python certify_box.py 19 99 out.jsonl       # K = 4 (default)
.venv/bin/python certify_box.py 23 27 out-k0.jsonl K=0
```

`certify_box.py C0 C1 OUT [K=4|K=0] [MAXSECONDS]` certifies every c with C0 ≤ c ≤ C1 and appends one record per c
to OUT. The note uses K = 4 except K = 0 for c ∈ {23, …, 27, 32}. Re-running all c ≤ 1997 takes about 28 hours of
single-core time (at most about 7 minutes for one c); ranges can be run in parallel. Compare the `ok` field and the
margins of OUT with the records in `data/certificates/`.

The recorded runs used Python 3.12.16, python-flint 0.9.0, numpy 2.5.5 and highspy 1.16.0.

## How the programs were made

The programs and the note were produced with Anthropic's Claude models through Claude Code, under the direction of
the author, who is responsible for them. The second implementations mentioned in the note were written by separate
model instances from the statements alone.

## License

Apache License 2.0 (`LICENSE`), for the programs and the data files.
