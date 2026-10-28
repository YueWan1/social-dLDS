# Code reference (function level)

The Python package `dlds_release/` is the Methods written as code, in two layers: `data/` (where the data are, the model state,
the frame sets) and `methods/` (the analyses), one module per section, each convention written once. `data` imports nothing from
`methods`. Statistics scripts (`plots/statistics/`) import only these two layers; figure scripts (`plots/figures/`) add `dlds_release.plotting`,
which no statistic imports. What the Methods compute lives in the package, so every published number comes from a package function
called by a statistics script; a drawing helper lives in `dlds_release.plotting` only when two or more figures use it, otherwise in
its figure script. A statistics script that needs an artifact which is not distributed (the keypoint-MoSeq results) says so in a
`# requires: <artifact>` line, and `reproduce.sh statistics` skips it without that artifact. The Julia model and the drivers of every fit are in `julia/` (section at the end).

| Methods section | module |
|---|---|
| Dataset and preprocessing | `data.paths`, `data.keypoints`, the dataset modules `data.dyadic` and `data.single` |
| Egocentric interaction feature encoding | `data.features` |
| Decomposed linear dynamical system | `julia/` (model, fits); `methods.refits` (re-fitted dictionaries) |
| Analysis Frames, Active frames and phases | `data.frames` |
| Reading the operators block by block, Geometry tests | `methods.operators` |
| Pose read-out and its test (V1) | `methods.readout` |
| Null methodology and significance reporting, Behavior enrichment | `methods.nulls` |
| (two-animal configurations, angles) | `methods.geometry` |
| (behavior bouts, c_9 pulses, c_15 events; Fig 7) | `methods.timecourse` |
| keypoint-MoSeq baseline (dyadic syllables on the transitions, ω̄) | `methods.syllables` |
| Behavior enrichment, decoding paragraph (Fig 7f) | `methods.decoding` |

Run any script from the repository root with the package on the path (or use `bash reproduce.sh statistics | figures | audit |
test`):

```bash
PYTHONPATH=$PWD python3 plots/statistics/S2_dictionary_robustness.py
PYTHONPATH=$PWD python3 plots/figures/S2_dictionary_robustness.py
```

Statistics scripts write `out/statistics/<figure>/*.json`; figure scripts read those files and write one pdf per piece to
`out/figures/<figure>/`, plus `<figure>_preview.pdf`, the pieces assembled at the printed size.

---

## `dlds_release/data/paths.py` — where the data are (from the August release, unchanged)

| name | what it gives |
|---|---|
| `REPO`, `ROOT`, `RAW_ROOT`, `RESULTS_ROOT`, `OUT`, `DERIVED` | repository, data root, third-party source data, analysis results (default `ROOT/dLDS/results`), regenerated output, small artefacts shipped in git. Each root is read from an environment variable, then `paths.yml`, then a default. |
| `require(path, what)` | returns `path` if it exists, otherwise raises with the step that produces it (download, conversion, feature build) |
| `results_path(*parts)` | a path under `RESULTS_ROOT`, not created |
| `dyadic_cs_dir()` | directory of the published dyadic coefficients (`cs_mouseNNN.npy`, 69 sessions) and `F_universal.npy` |
| `dyadic_dictionary()` | the published dyadic dictionary F̄30 (15 × 27 × 27), from `derived/dyadic/` when shipped |
| `single_fit_dir()`, `single_dictionary()` | the single-mouse joint fit (5 sessions) and its dictionary (15 × 16 × 16) |
| `moseq_results(dataset)` | keypoint-MoSeq `results.h5` of the published fits (`'single'`: κ = 5000; `'dyadic'`: κ = 3 × 10⁴) |
| `feature27_dir()`, `feature16_dir()`, `preprocessed_dir()` | model inputs (dyadic 27-D, single-mouse 16-D) and cleaned CalMS21 keypoints |
| `out_dir(*parts)` | creates and returns a directory under `OUT` |
| `write_statistics(figure, name, data, **dump)`, `read_statistics(figure, name)`, `statistics_path(figure, name)` | the json files between the two script layers, `out/statistics/<figure>/<name>.json`: every statistics script writes through the first, every figure script reads through the second (which names the script to run when the file is missing) |

---

## `dlds_release/data/keypoints.py` — cleaning of the CalMS21 keypoints

| function | what it does |
|---|---|
| `CONF_THRESHOLD`, `BAD_FRAME_FRACTION` | 0.5 and 0.6 |
| `qc_confidence(keypoints, scores, label)` | low-confidence samples (score < 0.5) of each keypoint interpolated linearly in time, held at the ends; the frames with > 60% low-confidence samples flagged (and their labels interpolated when given). Moved unchanged from `features/build_feature27_dyadic.py`, which now imports it |
| `smooth_keypoints_simple(keypoints, sigma)` | Gaussian smoothing in time (`mode='nearest'`); the model input uses sigma 2, the figures sigma 1 |

---

## `dlds_release/data/features.py` — Egocentric interaction feature encoding: state layout and the observation map D

| name | value / what it does |
|---|---|
| `SELF`, `DIST`, `DIRC` | slices 0:14, 14:25, 25:27 of the 27-D dyadic state (resident pose, eleven inter-animal distances, intruder direction) |
| `INPUT` | 0:25, SELF and DIST: the input columns of every read-out row |
| `BLOCKS`, `BLOCK_PAIRS` | the three blocks by name; the nine (target, source) pairs in row-major order, SELF←SELF first |
| `DIST_NAMES`, `DIST_ORDER` | the eleven distances in feature order (centroid, nose, ears, neck, hips, tail base pairs; resident nose to intruder head, body, tail) and the fixed display order of every distance plot (centroid, then tail to nose, then nose to intruder) |
| `SELF_PARTS`, `SINGLE_PARTS` | the seven SELF keypoints (nose … tail base) and the eight single-mouse keypoints (spine4 … left ear), each (forward, left) |
| `normalise(y)` | x = D⁻¹y: divide each dimension by its temporal s.d. (ddof 1, floor 10⁻³), then the whole session by the 99th percentile of \|x\| (floor 10⁻⁶); one D per session, as in the fits (`julia/drivers/profiles.jl`) |
| `pixels_per_unit(y)` | the diagonal of D for one session: px per normalised unit, per dimension |

---

## `dlds_release/data/dyadic.py` — the CalMS21 dataset: what is on disk and how to read it

The state layout and `normalise` / `pixels_per_unit` are re-exported from `features` (so `dyadic.SELF` works).

| name | value / what it does |
|---|---|
| `SUBSTRATE`, `GEOMETRY`, `SOCIAL`, `PARTNER_OF`, `FAMILY` | operator families of Fig 4d, by operator number (f_k is array slot k − 1): substrate 2 3 6; geometry 4 11 10; social 9 15; f_7, f_8 read through f_4, f_15; unused 1 5 12 13 14 |
| `REFITS`, `refit_dir(rel)` | the 14 re-fitted dictionaries of Supp. Figs S1c and S2: `(kind, seed, relative cs directory)`, kind `all_frames` (seeds 1, 2) or `snippets` (seeds 1–5, 7–11, 14, 15); the full path of one (its `F_universal.npy` sits next to the coefficients) |
| `LABELS`, `ATTACK`, `INVESTIGATION`, `MOUNT`, `OTHER` | CalMS21 label codes 0–3 |
| `dictionary(cs_dir=None)` | the 15 operators: F̄30 by default, or the dictionary of a re-fit (cached) |
| `sessions()` | the 69 session ids with coefficients (mouse036, 96 frames, is not among them) |
| `coefficients(sid, cs_dir=None)` | (15, T − 1) coefficients of one session; column t is the step x_t → x_{t+1} |
| `absent(sid)`, `present(sid, n)` | per-frame flag, resident removed from the cage (video-based detection; 2,079 frames in all); per-transition flag, the resident in view on both frames t and t + 1 |
| `labels_next(sid, n)` | raw CalMS21 label of the frame each step produces (t + 1), one per transition |
| `features_raw(sid)` | (27, T) model input in px before normalisation (cached) |
| `median_px()` | (27,) median over sessions of the px-per-unit factors of the state (cached); draws normalised vectors in px (Fig 5b axes) |
| `self_px()` | `median_px()` of the SELF dimensions; used to draw poses in px. The neck-y dimension is identically zero in the egocentric frame and is set to 0 |
| `transitions()` | **the one entry point to the pooled dyadic data** (cached; `frames.table`): `sids`, `n`, `bounds`, `session`, `valid` = `present`, `labels` (t + 1), `XI` / `XO` (normalised SELF on the input / produced frame), `X27` (the whole normalised state on the input frame), `separation` (mean of the eleven distances on the input frame, px) |
| `pooled_coefficients(cs_dir=None)` | (15, N) coefficients of all sessions, aligned with `transitions()` |
| `near(C)` | the near frames: present transitions with c_4 = 0 (S6c, Fig 6a, b, Fig 7b) |
| `GEOMETRY_ROWS` | the output row each geometry operator is read through: f_4 DIST, f_11 and f_10 DIRC (S5, Fig 5a) |
| `intruder_position(frame)` | per transition, the intruder's centre in the resident's egocentric frame from the DIRC features (px; x forward, y left), on the produced (`'next'`) or input (`'input'`) frame (cached; Fig 5b, c) |
| `produced_state()` | the whole normalised state on the produced frame, (27, N) (cached; S5 level form, Fig 6a, b) |
| `mean_pose_direction()` | m̂, the unit mean SELF input pose of the present transitions (orients `operators.row_svd`; S5, Fig 5a) |
| `READOUT_KIND`, `readout_block(Fm, kind)` | how each read operator's pose read-out is made (Supp. Fig. S4: f_2, f_6 `eig2`, f_3 `eig1`, f_9, f_15 `row`) and the matrix it uses: SELF←SELF, or the SELF row with inputs SELF ∪ DIST (S2, S4, S6, Fig 6b) |
| `mars_keypoints(sid)` | the MARS keypoints as tracked, (T, mouse, xy, keypoint) px, and their confidences (read by `geometry.keypoints` and the Fig 7d frames) |
| `intruder_bearing(frame)` | atan2(y, x) of `intruder_position(frame)`, + = left (Fig 6a, b, Fig 7e) |

---

## `dlds_release/data/single.py` — the single-mouse dataset

| name | what it is / does |
|---|---|
| `FORWARD_HOLD`, `STRONG_TURN`, `WEAK_TURN`, `OPERATORS` | 14, 2, 6. **Single-mouse operators are named by their array slot** (f_14 = Fs[14]); the dyadic dictionary names f_k = F[k − 1] |
| `READOUT_KIND` | prediction type per operator for `readout`: f_14 `eig1`, f_2 and f_6 `eig2` |
| `dictionary()` | (15, 16, 16) operators |
| `sessions()` | the five sessions that pass tracking QC |
| `coefficients(sid)` | (15, T − 1); column t is the step x_t → x_{t+1} |
| `features_raw(sid)` | (16, T) egocentric pose in px |
| `transitions()` | the transition table (`frames.table`): `sids`, `n`, `bounds`, `session`, `valid` (all True), `XI` / `XO` (normalised pose on the input / produced frame) |
| `pooled_coefficients()` | (15, N) aligned with `transitions()` |
| `syllables(sid)` | (T,) keypoint-MoSeq syllable of each frame of one session (κ = 5000 single-mouse fit; not distributed) (Fig 1c) |

---

## `dlds_release/data/frames.py` — Analysis Frames, Active frames and phases (both datasets)

| name | value / what it does |
|---|---|
| `THRESHOLD` | 0.0: an operator is active when its coefficient is exactly non-zero; its phases are c > 0 and c < 0 (both datasets; 2026-10-26) |
| `POSE_FRAME` | `"next"`: poses (and labels) are read on the produced frame x_{t+1} |
| `MIN_FRAMES`, `MAX_FRAC` | 500 and 0.95: a phase is read and tested only with at least 500 frames and when it covers at most 95% of the valid frames (otherwise its mean pose is the mean pose: single-mouse f_14⁺, 99.3%) |
| `table(sids, n, valid, **per_session)` | pools per-session arrays into one transition table aligned with the pooled coefficients: `sids`, `n`, `bounds`, `session`, `valid` and every keyword array concatenated along its last axis |

---

## `dlds_release/methods/operators.py` — Reading the operators block by block, Geometry tests

| name | what it does |
|---|---|
| `READ_ROWS`, `READ_DIRC`, `READ_PARTNER`, `read_blocks(m)` | the block pairs the text reads for each operator (solid boxes of S1b), the DIRC rows of f_9 / f_15 (dashed), f_7 / f_8 through their partners' rows; all of them for one operator |
| `block_profile(Fm)` | block-pair profile π: mean \|entry\| of each of the nine blocks, normalised to sum 1 (Methods, Eq. supp_block_profile) |
| `leading_directions(B, kind)` | `eig1` / `eig2`: real parts of the one / two leading eigenvectors of a square block (by \|λ\|), with the eigenvalues; `row`: leading left singular vector of a rectangular row, with the singular values |
| `output_axis(B, c, X_in, valid)` | u_1 of B signed by the operator's own output: the mean c_t B x_t over the positive phase projects positive (the predicted bearing of a DIRC row, Fig 6a, b; the axes u_11, u_10, Fig 5b) |
| `scalar_inputs(v, X_in)` | z = v_s · x^SELF and s = v_d · x^DIST per frame (Fig 5a) |
| `row_svd(M, m_hat)` | leading singular triple of a read-out row, v₁ signed so that its SELF part points along the unit mean pose (u₁ carries the sign) |
| `output_share(B, c, X_in, valid, thr)` | η₁: share of a block's output on its active frames along its leading left singular vector, Σ(u₁·W_t)² / Σ\|W_t\|², W_t = c_t B x_t; the check of a rank-one reading (S4a, S5 caption; replaces σ₁²/Σσ²) |
| `level_form(c, sg, y, present, bounds, min_frames)` | Pearson r between c(t) σ₁ v₁·x_t and u₁·x_{t+1} on the active present frames, per session (≥ 50 frames) and pooled; c may be shifted (S5c) |
| `rigid_rotation(pose, disp, pivot)` | how well a rigid rotation explains a keypoint displacement field (page plane, px): pivot and largest displacement, angle and R² of a rotation about the neck, R² about a free pivot (Supp. Note S3) |
| `usage(C)` | share of the pooled coefficient mass of each operator, Σ_t\|c_{m,t}\| / Σ_{j,t}\|c_{j,t}\| (Fig 1d, result_2) |

---

## `dlds_release/methods/readout.py` — Pose read-out and its test (V1), both datasets

| function | what it does |
|---|---|
| `predict(vectors, d_pos)` | d_pred (Eq. core_dpred): each direction signed along the positive phase's measured deviation; one direction → itself, two → unit(s₁v₁ + s₂v₂) |
| `readout(B, kind, c, XI, XO, valid, thr, frame)` | both phases of one operator: mean pose on the phase frames (c > thr / c < −thr, valid only; produced frame by default), d_emp = phase mean − mean input pose over valid transitions, d_pred (from `operators.leading_directions`), and V1 = \|cos(d_pred, d_emp)\| per phase (Eq. core_v1_axis) |
| `test(B, kind, c, XI, XO, valid, bounds, thr, frame, n_shift, seed, min_frames)` | V1 per phase against per-session circular shifts of c: in every replicate the phase means, the signs and d_pred are recomputed (phase sums for all shifts by `nulls.shifted_sums`); returns obs, null, p (upper), z, n per phase |
| `plane(B, kind, ro, c, XO, valid, thr, n_show, seed, min_frames)` | display data for the leading-plane panels (S3a, S4b): the plane of the two leading eigen-directions or left singular vectors, first axis signed along the positive phase; up to 2,200 active frames (random, seed 0) projected on it with their c; projected d_pred and the read-out's directions; per phase: n, \|cos\|, angle, in-plane share, norm and projected unit d_emp; r(\|c\|, \|projection on d_pred\|) |
| `summary(B, kind, c, XI, XO, valid, bounds, thr, frame, X_in, n_shift, seed)` | **everything a read-out figure shows for one operator**, json-ready, plus the `readout` dict: kind; spectrum; n and share of valid frames per phase; `plane`; `test` for each phase within `frames.MIN_FRAMES` / `MAX_FRAC`; for a row with `X_in`, `operators.output_share`. Used by the S3 and S4 statistics |

---

## `dlds_release/methods/nulls.py` — null models, p values and enrichment, written once

| function | what it does |
|---|---|
| `N_SHIFT`, `SEED` | defaults 1,000 replicates and seed 0 |
| `session_lags(bounds, n_shift, seed)` | one lag per session per replicate, uniform on the non-zero lags 1..T − 1, drawn for **every** session in a fixed order. Any two statistics computed with the same seed therefore see the same shifts |
| `p_upper(obs, null)`, `p_lower(obs, null)` | Monte Carlo p = (b + 1)/(N + 1), b = number of null values ≥ obs (upper) or ≤ obs (lower) |
| `z_score(obs, null)` | (obs − null mean)/null s.d., s.d. with ddof = 1 |
| `shift_series(x, bounds, lags_i)` | one replicate: every session's slice of a pooled series (coefficients, an indicator, labels) rotated by its lag, `np.roll(x, lag)`; every function here shifts in this direction |
| `shifted_sums(X, mask, bounds, lags)` | sums of the columns of X over a mask shifted per session, observed (lag 0) and for every replicate, from one FFT cross-correlation per session (used by `readout.test`) |
| `statistic_null(stat, x, bounds, n_shift, seed)` | general per-session circular-shift null: `stat` recomputed on `shift_series(x, ...)` for each replicate. For read-out tests (pose \|cos\|, Pearson r of a drive) where the coefficient series is shifted and the statistic recomputed |
| `enrichment(labels, active, reference)` | E_b(S) of Eq. enrichment for every label, without a null (S6c, Fig 7e text) |
| `label_enrichment(active, reference, labels, bounds, ...)` | **the one enrichment implementation.** E_b = P(label b \| active ∧ reference) / P(label b \| reference) for each label, with the reference set either all present transitions or the near ones. Null: the active indicator shifted per session against the unshifted reference set and labels; counts for all shifts from one FFT cross-correlation per session. `drop` leaves one session out. Returns `enrichment`, `null_mean`, `null_sd`, `p_upper`, `p_lower` per label |
| `permutation_p(stat, M, n_perm, rng)` | stat(M) against random permutations of the entries of M; returns observed value, null mean, upper p (Supp. Fig. S1b) |

---

## `dlds_release/methods/geometry.py` — vector and angle helpers; two-animal geometry in each animal's frame (Fig 6a, b, S6c)

Keypoints cleaned with sigma 1; read on the produced frame t + 1, aligned with `dyadic.transitions()`. Resident frame: origin at the
mean of nose, neck, hips and tail base, x from tail base to neck, y to the left. Intruder frame: origin at its centroid, x from the
centroid to its neck.

| function | what it does |
|---|---|
| `GROUPS`, `heading_group(h)` | the four relative-heading groups (same heading \|h\| < 45°, faces left 45–135°, opposite \|h\| > 135°, faces right) |
| `keypoints(sid)` | (2, 2, 7, T) cleaned keypoints of one session |
| `geometry()` | **the one entry point** (cached): per transition the resident and intruder shapes in their own frames (px), the intruder centre in the resident frame, the resident centre in the intruder frame, the relative heading and its group |
| `resultant(a)` | mean resultant length R and circular mean of angles |
| `resident_centred(geo, idx)` | one group of frames: the resident's mean shape, the intruder's mean shape at the group's mean position and circular-mean heading, the intruder centres, bearing R (position R) and heading R |
| `unit(v)`, `line_angle(a, b)` | v / \|v\|; the acute angle between the lines along two vectors (deg) |
| `angle_deg(v)` | the direction of (forward, left) vectors in deg, + = toward the left (DIRC axes, bearings, head angles) |
| `wrap(a)`, `wrap_deg(a)`, `line_distance_deg(a, b)` | angles wrapped to (−π, π] or (−180, 180]; the angle between two axes ignoring direction |
| `to_page(v14)`, `points_to_page(xy)` | egocentric (forward, left) → page coordinates: the resident faces up, its left on the left (a rotation, so angles keep their sense) |
| `to_frame(v, angle)`, `rotation(h)` | rotate vectors into a frame; a 2-D rotation matrix |
| `BODY_CENTRE`, `HIPS`, `kinematics(sid)` | Fig 7 kinematics (cached per session), per transition on the produced frame: distance between the body centres (mean of neck, hips, tail base), the resident's chase speed and the intruder's flee speed along the line joining them (central differences, px/s), the resident's forward speed and speed, its neck and tail base along its own axis from the hip midpoint, its hip midpoint relative to the intruder's centroid along the intruder's axis |

---

## `dlds_release/methods/timecourse.py` — coefficients around bouts, c_9 pulses, c_15 events (Fig 7)

Series are one session's, indexed by transition (label of the produced frame); times in transitions at 30 Hz.

| function | what it does |
|---|---|
| `MIN_BOUT`, `MARGIN`, `LOOKBACK` | 15 transitions; ±60 (2 s) clean window; 90 (3 s) look-back for the gate |
| `sessions(tr)`, `runs(mask)` | (index, id, slice) per session of a transition table; runs of True (end exclusive) |
| `bouts(labels, present, behaviour)` | runs of one label ≥ `MIN_BOUT` whose ±`MARGIN` window is in the session and present |
| `window(x, t0, half)`, `lags_s(half)` | x[t0 − half : t0 + half]; its time axis in s |
| `average(A, decimals)` | mean and s.e.m. over aligned windows (rows; NaN ignored), json-ready |
| `majority_side(bearing, a, e)` | +1 / −1, the side the intruder occupies on most transitions of a bout (0 on a tie; such bouts join neither side) |
| `gate(c4, a, e)` | closing time before onset (None = closed throughout the look-back), reopening after offset, closed share in the bout, closed throughout, reopenings per s |
| `first_on_after_close(c, c4, a, e)` | the first c > 0 from the gate's closing to the offset, relative to onset |
| `pulses(c, keep)`, `landmark_phase(a, p, b)` | c_9 pulses trough to trough (prominence 0.02, ≥ 5 apart, 0.3–1.2 s, peak ≥ 0.05, every transition in `keep`); the pulse on a 0–1 axis with the peak at 0.5 |
| `events(c, inside, present)` | runs of c > 0 inside a frame set, aligned at their peak (≥ 0.05), ±15 transitions present |

---

## `dlds_release/methods/syllables.py` — keypoint-MoSeq syllables of the dyadic fit (κ = 3 × 10⁴)

| function | what it does |
|---|---|
| `usage(z)` | share of all frames labelled with each syllable index (−1 = unlabelled); either fit (Fig 1c with `single.syllables`) |
| `substantive()` | syllables used on ≥ 0.5% of all frames of the fit (28), through `usage` |
| `on_transitions()` | per transition of `dyadic.transitions()`: the syllable of the produced frame and the resident's angular velocity across the transition (keypoint-MoSeq heading; ω > 0 = left turn, checked against the keypoint body axis) |
| `mean_omega()` | ω̄ of each substantive syllable over its present transitions |
| `Z_ENRICHED`, `enrichment(behaviour)` | `nulls.label_enrichment` of each substantive syllable on the present transitions, with z; a syllable is enriched when z > 2 |

---

## `dlds_release/methods/decoding.py` — decoding the labels (Fig 7f)

| function | what it does |
|---|---|
| `ELIGIBLE`, `CANDIDATES`, `FIRST` | sessions with ≥ 0.5% attack / 1% mount / 2% investigation; the eight candidate operators; f_10 for the tie rule |
| `eligible(labels, session, n, behaviour)` | the eligible sessions |
| `per_session(X, labels, session, sessions, behaviour)` | leave one session out (StandardScaler + balanced logistic regression), [(session, AUC, n_pos × n_neg)] |
| `weighted(auc, w)`, `boot_sd(auc, w)` | the pair-weighted AUC; its s.d. over 200 session resamples (seed 0) |
| `greedy_minimum(evaluate)` | the ladder: lowest single operator first (f_10 when within one s.d.), then the addition with the lowest AUC |

---

## `dlds_release/methods/refits.py` — Re-fitted dictionaries (Supp. Fig. S2)

| function | what it does |
|---|---|
| `P_FLOOR`, `MIN_NEAR`, `OTHER_P` | 1/1001, 500 near frames, 0.01 |
| `functions(F, C, tr, lat_thr)` | the five functions looked for in one dictionary, each on its own: forward hold, distance gate (and the near frames it defines), bend substrate (thresholds calibrated on F̄30), bearing compass, attack- and mount-specific phases (`nulls.label_enrichment` on the near frames, other labels p ≥ 0.01, leave-top-session-out p ≤ 0.01); also the largest near investigation enrichment |

---

## `dlds_release/plotting/` — everything that draws (figure scripts only)

`plotting/__init__.py` keeps `load_font` (a portable font for the PIL-drawn clip frames of `kpms_clip_video_frames`); the Fig 1–3
diagram and video-clip helpers of the August release live here too (`lds_topchain`, `empirical_wireframe`, `kpms_clip_video_frames`).

---

## `dlds_release/plotting/style.py` — printed size and type

| name | what it is / does |
|---|---|
| `TEXTWIDTH_MM` | 130.7 mm, the text width of the journal template; every composite is 130.7 mm wide |
| `MIN_PT`, `BASE_PT` | 6.5 pt floor for every text item (mathematical sub/superscripts excepted), 7 pt body |
| `FAMILY_COLOUR` | Fig 4d family colours for data marks |
| `OPERATOR_COLOUR` | f_4 orange, f_11 purple, f_10 brown: the geometry operators side by side (Fig 5b, S5) |
| `LEFT_MM` | 10 mm, the left edge of a plot with a y axis in Figs 5 and 6 (one figure until 2026-10-27) |
| `use()` | matplotlib defaults: font sizes, line widths, TrueType fonts in pdf |
| `figure(width_mm, height_mm)` | a figure of exactly that printed size |
| `small_text(fig)` | every visible text item below `MIN_PT` |
| `save(fig, path, width_mm, height_mm)` | writes the piece as pdf at its exact size (no tight bounding box); **refuses** to write if any text is below `MIN_PT` or the size is wrong |
| `family_colour(m)` | Fig 4d family colour of f_m for data marks; lighter shades for f_7 / f_8; grey for unused operators (moved from `dyadic`) |

---

## `dlds_release/plotting/labels.py` — what the figures write, and how

Every word and number format on a figure comes from here (user 2026-10-27). Rules: (1) every number carries its symbol or words
saying what it is (`|cos| = 0.97`, `d_emp⁺: 98% in plane`; a column header counts); (2) notation as in the manuscript: operators
bold italic (`\mathbfit{f}_m`, the manuscript's `\bm{f}_m`), a phase as a superscript sign (f_m⁺, f_m⁻), vectors bold italic, true
minus signs; (3) |cos|, r, λ, σ with two decimals, fold enrichment one decimal and ×, shares as whole percents followed by what
they are a share of, p three decimals with `<` at the floor of the test; (4) the words for a quantity are fixed here; (5) text black.

| function | what it writes |
|---|---|
| `op(m)`, `phase(m, sign)` | **f**_m, **f**_m⁺ / **f**_m⁻ |
| `D_PRED`, `d_emp(sign)`, `vec(name, k)`, `vec_part(name, k, part)`, `COS_PRED_EMP` | **d**_pred, **d**_emp, **d**_emp⁺ / **d**_emp⁻, **u**_k / **v**_k, **v**_{4,s}, \|cos(**d**_pred, **d**_emp)\| |
| `MEAN_POSE` | x̄^SELF |
| `USAGE_OF_FRAMES`, `USAGE_OF_MASS`, `ranked(what)`, `at_least(k, n, threshold)` | `% of frames`, `% of \|c\| mass`; `syllables, ranked by usage`; `21 of 72 ≥ 0.5%` (Fig 1c, d) |
| `R(v, of)` | `bearing R = 0.90`, a mean resultant length |
| `vec_prime(k, sign)`, `delta(deg)` | ±**u**′_k, a DIRC-row axis; `Δ = 5°`, a bearing error (Fig 6a, b) |
| `coef(m)`, `coef_dev(m)`, `coef_abs(m)`, `seconds(t, unit)` | c_m, c_m − c̄_m, \|c_m\| (Fig 7); a time tick `−2 s`, `+1` with a true minus |
| `p_text(p, floor)`, `p_label(p, floor)` | `.009`, `<.001`, `2.0×10⁻⁴`; `p = .009`, `p < .001` (moved here from `panels`) |
| `cos(v)`, `r(v, of, kind)`, `R_ABSC_PROJ`, `z(v)` | `|cos| = 0.97`; `r = 0.88`, `r(|c|, |proj|) = 0.88`, `median r = 0.97`, `pooled r = 0.95`; `z = 24.7` |
| `angle_to(a, deg)` | `v_{4,d}: 2°`, an angle when the panel title names the reference |
| `fold(v)`, `share(v, of)` | `3.7×`; `5% of attack` |
| `in_plane(v, sign)`, `output_on(v, name, k, sep)` | `d_emp⁺: 98% in plane`; `98% of output on u₁` (one or two lines) |
| `eigenvalue(k, v)`, `singular_value(k, v)` | `λ₁ = +0.90`; `σ₁ = 0.93` |
| `not_tested(n, frac)` | why a phase has no test: `on 99% of frames, not tested` / `47 frames, not tested` / `no frames` |

---

## `dlds_release/plotting/panels.py` — drawing primitives used by every figure

| function | what it does |
|---|---|
| `axes_mm(fig, W, H, x, y, w, h)` | axes placed in mm from the bottom left of a W × H mm piece |
| `despine(ax, sides)` | removes the top and right frame lines (or the ones named) |
| `tidy(ax)` | a data plot's frame: `despine` and short ticks (Figs 5–7) |
| `two_animal_cell(ax, resident, intruders, lim, dots, deviation, mean_shape)` | two animals in the resident's frame: the other animal's centre per frame (dots), intruder mean shape(s) (solid or dashed, any colour), the mean shape (grey dashed), the resident (blue) and its deviation (red arrows) (S6c, Fig 6a, b) |
| `letter(fig, W, H, x, y, s)` | the panel letter, lowercase bold 8 pt, top-left anchored: the only bold text in a figure (`LETTER_PT`) |
| `heading(fig, W, H, x, y, s, ha)` | a plot or group title in the keypoint-MoSeq style: what the plot shows, lowercase start, regular weight, centred over its plots |
| `text(fig, W, H, x, y, s, size=None, ...)` | black text at a position in mm (default 6.5 pt) |
| `operator_matrix(ax, M, vmax=None, row_labels=False)` | one operator or one block of it on a symmetric RdBu_r scale; SELF / DIST / DIRC edges drawn from the matrix shape (27 × 27, 11 × 25, ...); optional SELF / DIST / DIRC row labels |
| `readout_cells(cells, K, xbar)` | converts normalised `pose`, `d_emp`, `u_row` of each read-out cell to page coordinates in px; the prediction is drawn along K·u_row at the length of the measured deviation |
| `readout_box(cells, mean_xy)` | one common box (half width, bottom, top in px) for a set of cells, so all skeletons share one scale |
| `draw_readout(ax, cell, mean_xy, box)` | one read-out: mean pose dashed grey, resident pose, prediction (green), measurement (red) |
| `histogram(ax, values, line, text, xlim, n_bins, xticks, line_colour, colour)` | values on a fixed range with one marked value (vertical line) and an optional label; with a label, bars and line keep to the lower half; no y tick labels (S5e: per-session r with its median) |
| `null_histogram(ax, null, obs, text, ...)` | `histogram` for a null: grey bars, the observed value in red (S3, S4) |
| `eigenvalues(ax, values, used)` | eigenvalues of a square block in the complex plane with the unit circle; the `used` leading ones green, the rest grey (S4a) |
| `singular_values(ax, s, used=1)` | singular values of a rectangular block as bars; the `used` leading ones green (S4a) |
| `eigenplane_cloud(ax, points, c, d_pred, axes_vectors, phases, lim, labels=True)` | active frames of one operator in its leading plane: dots coloured by c (coolwarm), leading directions grey (`AXIS_GREY`), d_pred green, unit d_emp of each phase dark red (+) / navy (−) (`PHASE_COLOUR`); `labels=False` leaves the arrows unlabelled for one `arrow_key` per row |
| `arrow_key(fig, W, H, x, y, items)` | one row of short coloured arrows with black labels, placed in mm (the key of S3b and S4b) |
| `preview(out_pdf, rows)` | assembles the pieces into one page at the printed size (a guide for the Illustrator composite) |

---

## `dlds_release/plotting/skeleton.py` — the resident skeleton

| name | what it is / does |
|---|---|
| `PARTS`, `BONES` | the seven SELF keypoints (`features.SELF_PARTS`) and the bones drawn |
| `RESIDENT`, `EMPIRICAL`, `PREDICTED`, `MEAN_POSE`, `INTRUDER`, `INTRUDER_DOT` | colours: resident blue, measured deviation red, prediction green, mean pose grey (dashed), intruder orange, the intruder's centre on each frame light orange |
| `ARROW_GAIN` | arrows drawn × 1.25 (stated in captions) |
| `to_page`, `points_to_page` | page coordinates, re-exported from `geometry` |
| `draw_pose(ax, pose_xy, ...)` | bones and keypoints of one pose; dashed for the mean pose |
| `draw_arrows(ax, pose_xy, field_xy, colour, ...)` | one arrow per keypoint (× `ARROW_GAIN`); arrows shorter than 2.5 px drawn as a ring |

---

## `dlds_release/plotting/readout_pieces.py` — the pieces of the pose read-out figures (S3, S4)

One column per operator, drawn from `readout.summary` entries; a figure script only chooses the operators, the column geometry and
the piece sizes, so S3 and S4 are drawn by the same code.

| function | what it draws |
|---|---|
| `Columns(x0, size, gap)` | column geometry in mm (`x(j)`, `centre(j)`); S3 uses 31 mm plots, S4 19.5 mm |
| `spectra(st, ops, cols, path, letter, heading, H, y)` | eigenvalues in the complex plane (`panels.eigenvalues`, λ of the used ones) or singular values (`panels.singular_values`, σ₁ and the output share on u₁) |
| `planes(st, ops, cols, path, letter, heading, H, y, key_x)` | leading-plane clouds on one axis range (`panels.eigenplane_cloud`, unlabelled arrows, one `arrow_key` on the line under the heading); axes named along v₁/u₁ and v₂/u₂ (y named once per kind of plane); below each, the in-plane share of each d_emp and, for two-phase operators, r(\|c\|, \|proj\|) |
| `nulls(st, ops, cols, path, letter, heading, n_shift, H)` | per phase \|cos\| and p against the null (`panels.null_histogram`), +c on the top row and −c below; a phase without a test says why (`labels.not_tested`) |

---

Other modules from the August release (`plotting/kpms_clip_video_frames.py`, `plotting/empirical_wireframe.py`,
`plotting/lds_topchain.py`) serve the single-mouse figures and will be reviewed with Figs 1–3.

---

## Scripts ported so far

### `plots/statistics/S1_operator_selection.py` → `out/statistics/S1/operator_selection.json`
Activation rate of the 15 operators on present transitions (c exactly non-zero; the \|c\| > 0.05 rates only check that the top ten
agree), the gap between the tenth and the eleventh rate, the block-pair profile of the ten engaged operators, and the share of π in
the blocks the text reads, tested by `nulls.permutation_p` (10,000 permutations, seed 20261021, one generator in row order).

| function | role |
|---|---|
| `boxes(m)` | the blocks read for f_m (for f_7 / f_8, their partner's) |
| `shuffle_test(Fm, keys, rng)` | share of π in those blocks and its permutation p |
| `main()` | computes and writes the json |

### `plots/statistics/S1_refit_f8_f15.py` → `out/statistics/S1/refit_f8_f15.json`
In each of the 14 re-fits, the operator j whose \|c\| time course best matches \|c_15\|, and r(j, \|c_15\|), r(j, \|c_15\| + \|c_8\|),
r(j, \|c_15\| + \|c_k\|) for the best other k (present transitions, pooled frames).

| function | role |
|---|---|
| `zscore_rows(X, mask)` | rows centred and scaled to unit norm on the masked columns (dot product = Pearson r) |
| `main()` | computes and writes the json |

### `plots/statistics/S2_dictionary_robustness.py` → `out/statistics/S2/dictionary_robustness.json`
Functional recurrence in F̄30 and the 14 re-fits (`refits.functions`; criteria in `refits.py` and in Methods) and the cells of Supp. Fig. S2.

| function | role |
|---|---|
| `cell(F, C, tr, near, k, sg, b, test)` | one phase for the figure: matrix with the phase made positive, `readout.readout` on the SELF row (`row`), enrichment, coverage of the near label frames |
| `main()` | runs all 15 dictionaries, picks F̄30's f_15+ / f_9+ and the four re-fits (of those with both units) whose weaker unit has the largest pose \|cos\|, writes counts, per-dictionary details and cells |

### `plots/figures/S1_operator_selection.py` → `out/figures/S1/`
`piece_a` activation rate (50 × 45 mm), `piece_b` coupling profile with share and p (78 × 45 mm), `piece_c_left` DIST rows of f_4
and f_7 (63 × 37 mm), `piece_c_right` re-fit correlations (62 × 37 mm); `main` writes the pieces and `S1_preview.pdf`.

### `plots/figures/S2_dictionary_robustness.py` → `out/figures/S2/`
`piece(st, behaviour, ...)` one row of five dictionaries: matrix with enrichment and null mean above, read-out skeleton below with
\|cos\| and coverage (130.7 × 54 mm); `main` writes `S2a.pdf` (attack), `S2b.pdf` (mount) and `S2_preview.pdf`.

### `plots/statistics/S3_single_readout.py` → `out/statistics/S3/single_readout.json`
`readout.summary` for f_14 (`eig1`), f_2 and f_6 (`eig2`) on the 16 × 16 operators (c exactly non-zero, produced frame, 1,000
shifts, seed 0); f_14⁺ covers 99.3% of frames (above `MAX_FRAC`) and is not tested. `main()` writes the json.

### `plots/figures/S3_single_readout.py` → `out/figures/S3/`
`readout_pieces.planes` (S3a, 130.7 × 59 mm) and `readout_pieces.nulls` (S3b, 130.7 × 50 mm) for f_14, f_2, f_6 with 31 mm columns;
`main` writes the pieces and `S3_preview.pdf`.

### `plots/statistics/S4_dyadic_readout.py` → `out/statistics/S4/dyadic_readout.json`
For f_2, f_6 (`eig2`) and f_3 (`eig1`) on SELF←SELF, and f_9, f_15 (`row`) on the SELF output row f[SELF, SELF+DIST] (14 × 25):
`readout.summary` (present frames, c exactly non-zero, produced frame, 1,000 shifts, seed 0), with the SELF-row output share. Not
drawn: the DIRC-row output share (2 × 25), σ₁²/Σσ², cos(d_emp⁺, d_emp⁻) for the rows, `operators.rigid_rotation` of the f_2 / f_6
phases (Supp. Note S3). `block(F, m, kind)` returns the read-out block; `main()` writes the json.

### `plots/figures/S4_dyadic_readout.py` → `out/figures/S4/`
`readout_pieces.spectra` (S4a, 130.7 × 35 mm), `planes` (S4b, 130.7 × 47 mm) and `nulls` (S4c, 130.7 × 50 mm) for f_2, f_3, f_6,
f_9, f_15 with 19.5 mm columns; `main` writes the pieces and `S4_preview.pdf`.

### `plots/statistics/S5_geometry_readout.py` → `out/statistics/S5/geometry_readout.json`
For f_4 (DIST rows) and f_11, f_10 (DIRC rows): the read-out block M_k = f_k[rows, SELF∪DIST] itself, its singular values,
σ₁²/Σσ², `operators.output_share`, the singular vectors (`operators.row_svd`: v signed so that v_s·m̂ > 0), the angles of v_s to the mean pose and of v_d
and −u_4 to the uniform vector, and the level form (pooled r of c σ vᵀx_t against uᵀx_{t+1} as a 2-D histogram with the
least-squares line; per-session r and median; `operators.level_form`, null by `nulls.statistic_null`). The gate: shares of 'other' and social labels per
|c_4| bin with the median separation, and the shares quoted in the text. Angles by `geometry.line_angle`.

### `plots/figures/S5_geometry_readout.py` → `out/figures/S5/`
`piece_ab` the v_s skeletons (a) and the distance weights (b) (130.7 × 40 mm), `piece_c` the pooled level form (130.7 × 33 mm),
`piece_d` the gate plot with a right axis (80 × 37 mm); `main` writes the pieces and `S5_preview.pdf`. The read-out blocks are not
drawn (user 2026-10-27); their output shares are in the json and the caption. Local helpers (only S5 draws them): `distance_lines` (unit vectors'
weights on the eleven distances in `DIST_ORDER`, against the uniform 1/√11) and `density` (a 2-D histogram of frames with a
least-squares line).

### `plots/statistics/S6_negative_bends_f9_headings.py` → `out/statistics/S6/negative_bends_f9_headings.json`
a, b: `readout.readout` of f_2 and f_6 (SELF←SELF, `eig2`), the negative phase's mean pose, d_emp, −d_pred and |cos|. c: f_9⁺ on the
near frames (present, c_4 = 0) in the four heading groups (`geometry.geometry`, `resident_centred`): share, n, bearing and heading R,
label enrichment over the near frames, mean shapes and up to 3,000 intruder centres per group.

### `plots/figures/S6_negative_bends_f9_headings.py` → `out/figures/S6/`
`piece_ab` the two negative bends with `panels.draw_readout` (64 × 38 mm), `piece_c` the four heading groups (130.7 × 48 mm); `main`
writes the pieces and `S6_preview.pdf`.

### `plots/statistics/F5_geometry_operators.py` → `out/statistics/F5/geometry_operators.json`
a: z and s of f_4, f_11, f_10 (`operators.row_svd`, `scalar_inputs`) in 25 px bins of the separation; P(c_4 ≠ 0) in 20 px bins by bearing
octant, the octant spread and the share of variance due to bearing. b: intruder positions with c_4 ≠ 0 (display sample) and the gate
radius; the f_11 / f_10 compass (eight sign groups, shares, means, display samples; axes by `operators.output_axis`; side and quadrant
shares). Present transitions, input frame. Ported from fig_scalars_vs_distance, diag_f4_bearing_independence, fig_f4_c7silent,
fig_c11_with_f7f10 (clean or input-frame present).

### `plots/figures/F5_geometry_operators.py` → `out/figures/F5/`
`piece_a`, `piece_b` and `F5_preview.pdf`. Local helpers: `polar_frame` (the egocentric polar axes of b), `page`. The August
`figures/fig05/make_all_panels.py` is removed (user 2026-10-27).

### `plots/statistics/F6_social_operators.py` → `out/statistics/F6/social_operators.json`
One row per operator (a f_9, b f_15; c attack). First and second cells: SELF row (`readout.readout`) and DIRC row
(`operators.output_axis`; circular mean, R, Δ, predicted side) per phase, head angle and |d_emp| in px. Third and fourth cells: the four heading groups of f_9± and f_15± on the near frames (`geometry.resident_centred`,
`nulls.enrichment`, `nulls.label_enrichment` for p), the drawn groups. c: P(attack) by centroid distance, overall and per positive
phase, and the fold ranges of the text. Panels c–f of Fig 5 until it was split in two (2026-10-27). Ported from
make_fig5_skeletons_unified (the f_15⁺ near-frame cell was a k-means cluster), make_fig6_f15_attack_vs_distance, paragraph_f9f15_numbers_present.

### `plots/figures/F6_social_operators.py` → `out/figures/F6/`
One row per operator (user 2026-10-27): `piece_row` draws a (f_9) and b (f_15) from `readout_cell` (c > 0, c < 0), `positive_cell`
(the drawn heading group of c > 0 on the near frames) and `negative_cell` (c < 0, the four heading groups); `scales` gives the scales
the two rows share (one read-out box, one frame for the positive-phase cells, one mm-per-px scale for the negative-phase cells).
`piece_c` (P(attack) against the separation and the heading-group key), `piece_ab_key` (the key of the bearing marks of a, b on a
transparent 106 × 4 mm page, drawn with the same `BEARING_ARROW` / `BEARING_STAR`; not in the preview) and `F6_preview.pdf`. Figs 5
and 6 were one figure until 2026-10-27 (advisor: one figure for f_4 / f_11, one for f_9 / f_15); c starts at `style.LEFT_MM`, as the
left plots of Fig 5.

### `plots/statistics/F7_bouts.py` → `out/statistics/F7/bouts.json`
Mount (c_9) and attack (c_15) bouts: c − mean and |c_4| ±2 s around onset and offset (mean, s.e.m., share active / closed per lag),
the gate per bout, the first f_m⁺ after closing, the peak of the mean curve. Investigation by the intruder's side (bearing on the
produced frame, `dyadic.intruder_bearing`, `timecourse.majority_side`): c_2, c_6, |c_4| ±1 s, in-bout phase shares. No keypoint-MoSeq
input. Ported from make_fig56_onset_offset_raw_present, make_figB_realtime (--c4 --present), diag_gate_three_behaviours_present.

### `plots/statistics/F7_syllables.py` → `out/statistics/F7/syllables.json` (requires the keypoint-MoSeq results)
e bottom: the syllable shares per 0.1 s bin around the investigation bouts of each side, stacked by ω̄, and the in-bout ω̄; coverage of
investigation frames by the substrate and by the syllables; the most enriched syllable (`nulls.enrichment`); the resident's speed per
syllable and per operator phase (result_8:56–60). Ported from make_figB_realtime, diag_invest_best_unit_ops_vs_syllables_present,
diag_speed_syllables_ops_present.

### `plots/statistics/F7_pulses_events.py` → `out/statistics/F7/pulses_events.json`
b: the example mount bout (c_9, pose along u_9 in the normalised space, r) and the c_9 pulses on the near frames (landmark axis; pose
along u_9, neck and tail from `geometry.kinematics`; per-pulse shares; mount share; hips in mount pulses). c bottom / d: the f_15⁺ events
in attack (peak ≥ 0.05; chase / flee / distance ±0.5 s, crossing, closest approach, event list with a match score), the near-frame
events. No keypoint-MoSeq input. Ported from make_fig5_f9_mount_c4, make_f9_cycle_trough_present, make_f9_pulse_shape_present,
make_fig6_f15_pulse_present.

### `plots/statistics/F7_decoding.py` → `out/statistics/F7/decoding.json` (requires the keypoint-MoSeq results)
The greedy-minimum ladders and the syllable references (enriched z > 2, all 28) with the paired session bootstrap of the text (10,000
resamples, seed 20261022). Per-set per-session AUCs cached in `decoding_cache.json` (about 15 min without it; skipped by the regression
test unless `SOCIAL_DLDS_SLOW_TESTS=1`). Ported from make_decoder_ladder_greedy_figs, make_decoder_ladder_within_figs,
decoder_greedy_claims_bootstrap (which used all frames, cleaned labels, label of t).

### `plots/figures/F7_temporal_dynamics.py`, `plots/figures/F7_video_frames.py` → `out/figures/F7/`
The data pieces of Fig 7 (a, b top / bottom, c top / bottom, e, f; e and f skipped without the keypoint-MoSeq statistics) and
`F7_preview.pdf`; d (two events, five frames each) and the two photographs of e from the videos, with `candidates/F7d_candidates.pdf`
for choosing d. Local helpers: `tidy`, `time_ticks`, `band`, `phase_ticks`, `ladder_labels` (the operator added at each rung beside its
point, placed off the line), and in the video script `frames`, `box`, `draw`, `strips`, `photos`.

### `plots/statistics/F1_operator_usage.py`, `F1_syllable_usage.py` → `out/statistics/F1/operator_usage.json`, `syllable_usage.json`
Operators and syllables of the single-mouse fits ranked by usage (`operators.usage`, `syllables.usage`), the count at or above
`syllables.USAGE_MIN`, the ratio across the threshold, and for the syllables the largest ratio between consecutive ranks. The
syllable script needs the keypoint-MoSeq fit (`# requires: moseq_single`).

### `plots/figures/F1_usage.py` → `out/figures/F1/`
F1c_usage, F1d_usage (56 × 30 mm each, same plot box and log axis). No local helpers.

### `plots/figures/F1_video_frames.py` → `out/figures/F1/`
F1a (2 × 2 video frames with the keypoints) and `candidates/F1a_candidates.pdf`. Local helpers: `keypoints`, `frames`, `draw`, `grid`.

### `plots/audit_figures.py`
Checks the written pieces of every figure (or the ones named) from the pdf text: the panel letters found (single lowercase bold at
`LETTER_PT`), any other bold text (mathematical bold symbols excepted), any text that is not black, the smallest text size, and the
printed size. Run after drawing; every piece of S1–S6 and Figs 5–7 passes (2026-10-27).

---

## `julia/drivers/` — every fit of the paper

| driver | what it does |
|---|---|
| `profiles.jl` | hyperparameters (`demo`, `single`, `dyadic`); `load_features` (the same D⁻¹ as `features.normalise`); `session_name` (`FEATURE27_mouse001.npy` → `mouse001`); `fit_dictionary` (with a retry at learning rates 0.2, 0.1, 0.05 on non-finite operators); `infer_coefficients`; `timed`, `parse_options`, `parse_ids` |
| `fit_one_session.jl` | one session, one seed (teaching example) |
| `fit_joint_sessions.jl` | one dictionary fitted jointly to several sessions, then their coefficients: the single-mouse dictionary (`--profile single`, five sessions in the order of `derived/single_mouse/params.txt`) |
| `fit_loso.jl` | dyadic fold k: fit on every other session (ascending order), infer train and held-out coefficients; resumable |
| `consensus.jl` | F̄30 from folds 001–030: sign-align to the first fold, then mean and s.d. |
| `infer_coefficients.jl` | coefficients of every session for a fixed dictionary (the 69 dyadic files) |

---

## `tests/`

| file | what it checks |
|---|---|
| `test_conventions.py` | the Methods on synthetic data with known answers (normalisation, transition tables, p formula, circular shifts against brute force, enrichment against counting, EVD / SVD read-outs, η₁, level form, rigid rotation, V1 on a planted direction, angles, bouts, gate times, pulses, events, the greedy ladder and its tie rule); seconds, no data |
| `test_regression.py` | every statistics script rerun from the data into a temporary output root and compared with `tests/reference/` (relative 10⁻⁹); about a minute |

