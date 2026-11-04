# Text on the figures

Every word and number a figure writes comes from `dlds_release/plotting/labels.py`, so that a quantity reads the same in every
figure. A new figure script follows the same rules:

1. Every number carries its symbol, or words that say what it is: `|cos| = 0.97`, `d_emp+: 98% in plane`, never a bare `0.97`.
   A column header counts as the label of the numbers below it.
2. Notation as in the manuscript: operators bold italic (f_m), a phase as a superscript sign (f_m^+, f_m^-), vectors bold italic
   (d_pred, d_emp^+, u_1, v_1); a minus is a true minus sign (`labels.MINUS`).
3. Formats: |cos|, r, lambda and sigma with two decimals; z with one; angles in whole degrees; fold enrichment with one decimal and
   `x`; a share as a whole percent followed by what it is a share of; p with `labels.p_label` (three decimals, `<` at the
   resolution floor of the test).
4. The words for a quantity are fixed in `labels.py` (`in plane`, `of output on u_1`, `not tested`); figure scripts do not write
   their own.
5. Text is black; colour is for data (`plotting/panels.py`, `plotting/style.py`). No text is smaller than `style.MIN_PT`.
