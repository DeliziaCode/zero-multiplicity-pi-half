# Re-run tests


Environments: A = Python 3.12.16, python-flint 0.9.0, numpy 2.5.5 (requirements.txt); B = Python 3.9.6, python-flint 0.6.0, numpy 2.0.2 (requirements-older.txt), for the programs whose recorded runs used it.
Each program was re-run from this repository (script, inputs from `data/` or `../shared`) with the python-flint, numpy and
mpmath of the virtual environment indicated, and its output compared with the recorded file in `<id>/output/`. Lines
printed by the memory-limit wrapper used for the runs were removed from the recorded files. "identical" = the output
is the same apart from run times. Commands are given relative to the folder of the id.

| id | command (python3 script args) | python-flint | wall time | result |
|---|---|---|---|---|
| member-tail-box | `tail_box.py 2000 20` | A | under 1 min | identical (88 lines) |
| member-tail-box | `tail_box_mirror.py 2000` | newer | under 1 min | identical (65 lines) |
| member-tail-box | `theta1.py 1000` | newer | under 1 min | identical |
| member-pin-pm | `pm_box.py all 32 0 13` | newer | about 1 min | identical (13 lines) |
| member-pin-pm | `pm_uniq.py 50` | newer | under 1 min | identical |
| member-pin-pm | `pm_hull.py` | newer | under 1 min | identical |
| member-pin-unique | `pin_unique.py 50` | newer | under 1 min | identical |
| member-pin-unique | `pin_unique_xcheck.py 50` | newer | under 1 min | identical |
| member-cells | `cell_ends.py 50 0 50` | newer | under 1 min | identical (89 lines) |
| member-cells | `cell_offsets.py 250 0 250 2,...,20` | newer | 29 s | identical (the same maxima 0.67876 / 0.6747). Other piece counts give other values: 50 pieces 0.68, 100 pieces 0.68517, 400 pieces 0.67717 for k = 20 (left) |
| layer-left-rows | `layer_left.py 2000 450 16 dump.json` | B | 209 s | printed output identical (90 lines); the json dump agrees with the recorded one except in the last 1-2 binary digits of some floats (numpy summation order) |
| layer-right-rows | `layer_right.py 2000 200 5000 16 dump.json` | B | about 14 min | printed output identical except that the table-file name is printed without its path; the json dump agrees up to last binary digits |
| far-rows | `far_rows.py 1000` | newer | 191 s | identical (50 lines) |
| far-window-ratio | `far_window_ratio.py` | newer | 60 s | identical (8 lines) |
| middle-weighted-sums | `monotonicity.py` | newer | 75 s | numbers identical (see note 1) |
| middle-weighted-sums | `tail_constants.py` | newer | 75 s | numbers identical; the printed radius of each exact decimal constant differs in the last digit (note 1) |
| middle-weighted-sums | `middle_sums.py` | newer | about 2 min | identical (57 lines) |
| middle-weighted-sums | `float_scan.py dense 1999 2150 out.jsonl` | float64 | a few minutes | all 152 lines: N, L, number of rows, maxima per regime and their arguments agree (maxima to 1e-12); `float_scan.py dense 2151 2300` and `geo` (N up to 10^8) not re-run |
| diagonal-constants | `diagonal_constants.py` | newer | under 1 min | identical (16 lines) |

Note 1: balls print the radius of the decimal comparison constants; this radius depends on the flint version only in the last printed digit.

## Appendix C and D ids (qmid-enclosure, qmid-large-balls, left-residuals, right-residuals, right-sliver, centring, weighted-far-sums, least-fixed-point)

- qmid-enclosure: `qmid_enclosure.py 1999 30000 2.85`, environment B, 306 s (script's own timer), output identical to the recorded one (223441959 pairs, max q_hi 3.026623822 at (3527,21), 132987 arb pairs, all but 0); only the bracketed timings differ.
- qmid-large-balls: `qmid_large_balls.py`, environment B, 86 s, output/ball.txt identical (22 lines) to the recorded ball.txt; TOTAL 2.944906.
- right-sliver: `right_sliver.py`, environment A, under 3 min, stdout identical to the recorded sliver.txt (except the last 'written' path line); output/sliver.json byte-identical to the recorded sliver.json.
- weighted-far-sums: `weighted_far.py 2000 450 16`, environment A, under 4 min, stdout identical (80 lines) to the recorded wallfar-u2000.txt (NS = 16 is accepted and unused).
- centring: `centring.py`, environment A, under 4 min, the three result lines have the same numbers as the recorded cent454.txt (only the labels of lines 2 and 3 were reworded); output/cent454.json byte-identical to the recorded cent454.json (c|delta| 7.5194 6.275 4.5701 6.3815; rooms 7.0076 17.631 19.2979 30.2305; middle centring 3.5998).
- right-residuals: `right_merge.py`, environment A, seconds, output identical to the recorded rsub454.txt, output/rsub454.json byte-identical; `right_table.py` prints 20 rows, 19 identical to the rows of the table of Appendix C, row m = 14 differs in the F^RA column only (script 0.0061, table 0.0062; the table value is larger). `right_pieces.py 0 1` (piece 0): 4 s of work, all 400 entries <= the recorded maxima over pieces 0..49 (ratio 0.83..1.0). The full runs `right_pieces.py 0 50` and `50 100` (about 100 pieces, estimated 15-25 min) were queued behind other runs for over 15 minutes and cancelled: not re-run in full; output/right454-0-50.json and right454-50-100.json are the recorded files.
- left-residuals: `left_table.py` (reads ../layer-left-rows/output and ../centring/output), seconds, 20 of 20 rows identical to the rows of the table of Appendix C.
- least-fixed-point: `lfp_inputs.py` then `lfp.py 1.0287 3.026624`, environment A, seconds each (lfp.py under 2 min); output/lfp-inputs.json byte-identical to the recorded lfp-inputs.json; lfp.py output identical to the recorded lfp-final.txt except its first two lines (input paths, program label): "EXACT post-fixed-point check F(xbar) <= xbar: True", X_far 4.378772693, 63 iterations, L1 and L2 as recorded.

## Appendix B ids (neighbour-cells, neighbour-envelope, left-section, right-section, block-inverse, right-window-ratio, sliver-integral)

- neighbour-cells: `neighbour_cells.py 2000 20 64 0 0 4 64` and `2000 20 32 q kk 4 64` for (q,kk) = (3,2),(8,3),(15,4),(24,5); environment A; each run roughly 2-10 min incl. queue; all 5 outputs IDENTICAL to the recorded files (22 lines each, timings ignored). Note: the recorded runs used the 7th argument DELTAINV = 64 (with the default 16 the adjacent-row entry m = p differs: wider/narrower enclosure); the note's "last 1/64 of the cell" agrees.
- neighbour-envelope: `neighbour_envelope.py 4000` IDENTICAL (7 min wall mostly queue); `neighbour_envelope_2.py --part A --pieces 4000 16000 --out F` (83 s) IDENTICAL to output/nbrenv-A.txt; `--part B --out F` (103 s) IDENTICAL to output/nbrenv-chain.txt.
- left-section: `restrict_entries.py` (20 s) IDENTICAL to recorded text and Usec.json byte-identical; `signed_hulls.py output/pieces output out.json` (10 s) signed.json byte-identical, 0 violations; `section_pieces.py coarse 0 1`, `fine 0 1`, `fine 49 50`, `coarse 9 10` rerun (406 s, 107 s, 50 s, ~170 s compute): the pickles are NOT byte-identical to the recorded ones: 318/400, 30/32, 31/32 and 303/400 entries identical, the others differ by at most 3.6e-13 (coarse) / 1.5e-11 (fine) in midpoint and by up to 1.1e-9 relative in radius (fine, cell 1); max recorded radius 1e-1. Not re-run: the other 56 intervals (12-80 s each, ~50 min total).
- right-section: `right_pieces.py 0 1` (61 s): piece 0 enclosures lie inside the recorded hull and U <= recorded max for all 400 entries (max ratio 1.000000: piece 0 attains the max for some entries); `right_section_merge.py` (2 s) IDENTICAL to recorded text and rsub.json byte-identical. Not re-run: pieces 1..99 (~1 min each, ~100 min).
- block-inverse: `block_inverse.py` (3 s) IDENTICAL to recorded B-final text (15 lines) from the recorded pickles; `float_reference.py 999` (231 s) text and ref pickle IDENTICAL; c = 9999, 99999 not re-run (same script, larger c, longer); intervals recomputed see left-section line (not byte-identical, last-bit differences).
- right-window-ratio: `right_window_ratio.py` (245 s incl. queue) IDENTICAL (10 lines).
- sliver-integral: `sliver_integral.py 1000 5 0.05 4000` (80 s) IDENTICAL (5 lines) to output/sliver2-u1000.txt.

Notes:
- Output text labels 'U454' were renamed 'Usec' (and 'with 454 entries' -> 'with new entries', JSON key crr454 -> crr) in scripts and recorded copies.
- section_inputs.json is the recorded input table (generator reads files outside the repository); left-section's restrict_entries and right-section's merge need it.
- Pickle names renamed B-coarse-c* -> coarse-c*, B-fine-f* -> fine-f*, B-ref-N-c* -> ref-N-c*.
- privacy_screen: only 'local file path' false positives on script names like section_pieces.py / LzZ.log; no data file hits.
