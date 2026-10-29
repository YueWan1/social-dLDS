"""The conventions of the Methods, checked on small synthetic data where the right answer is known (no data needed, seconds).

Run with `pytest tests/` or `python tests/test_conventions.py`.
"""

import numpy as np

from dlds_release.data import features, frames

from dlds_release.methods import action_prediction as ap, angles, configuration, decoding, nulls, operators, timecourse

RNG = np.random.default_rng(0)


# ---- features: the observation map D -------------------------------------------------------------------------------------------
def test_normalise_is_D_inverse():
    y = RNG.normal(size=(5, 400)) * np.array([[1.0], [10.0], [0.5], [3.0], [100.0]]) + 7.0
    x = features.normalise(y)
    assert np.allclose(x, y / features.pixels_per_unit(y)[:, None])
    assert np.isclose(np.quantile(np.abs(x), 0.99), 1.0)
    assert np.allclose(features.normalise(3.0 * y), x)  # a change of unit (px -> mm) leaves x unchanged


def test_dyadic_layout():
    assert (features.SELF, features.DIST, features.DIRC) == (slice(0, 14), slice(14, 25), slice(25, 27))
    assert features.INPUT == slice(0, 25) and len(features.DIST_NAMES) == 11 == len(set(features.DIST_ORDER))
    assert features.BLOCK_PAIRS[0] == ("SELF", "SELF") and len(features.BLOCK_PAIRS) == 9


# ---- frames: the transition table ------------------------------------------------------------------------------------------------
def test_transition_table_alignment():
    n = [3, 2]
    tr = frames.table(("a", "b"), n, [np.ones(3, bool), np.array([True, False])],
                      XO=[np.arange(3)[None], np.arange(10, 12)[None]])
    assert list(tr.bounds) == [0, 3, 5] and list(tr.session) == [0, 0, 0, 1, 1]
    assert list(tr.valid) == [True, True, True, True, False] and tr.XO.shape == (1, 5)


# ---- nulls -------------------------------------------------------------------------------------------------------------------------
def test_p_value_formula():
    null = np.arange(1000, dtype=float)
    assert nulls.p_upper(1e9, null) == 1 / 1001 and nulls.p_upper(-1.0, null) == 1.0
    assert nulls.p_upper(998.5, null) == 2 / 1001 and nulls.p_lower(0.5, null) == 2 / 1001


def test_session_lags_are_non_zero_and_within_sessions():
    bounds = np.array([0, 50, 80, 200])
    lags = nulls.session_lags(bounds, 500, 0)
    for lag, T in zip(lags, np.diff(bounds)):
        assert lag.min() >= 1 and lag.max() <= T - 1


def test_circular_shift_sums_match_brute_force():
    bounds = np.array([0, 40, 100])
    X, mask = RNG.normal(size=(3, 100)), RNG.random(100) < 0.3
    lags = nulls.session_lags(bounds, 20, 1)
    obs, null = nulls.circular_shift_sums(X, mask, bounds, lags)
    assert np.allclose(obs, X[:, mask].sum(1))
    for i in range(20):
        shifted = nulls.shift_series(mask, bounds, [l[i] for l in lags])
        assert np.allclose(null[i], X[:, shifted].sum(1))


def test_circular_shift_enrichment_matches_counting():
    bounds = np.array([0, 300, 700])
    labels = RNG.integers(0, 4, 700)
    active = (labels == 2) | (RNG.random(700) < 0.1)
    reference = RNG.random(700) < 0.8
    e = nulls.circular_shift_enrichment(active, reference, labels, bounds, n_shift=50)["enrichment"]
    for b in range(4):
        expected = np.mean(labels[active & reference] == b) / np.mean(labels[reference] == b)
        assert np.isclose(e[b], expected)
    assert np.allclose(nulls.enrichment(labels, active, reference), e)  # the ratio alone agrees with the null version


# ---- operators: reading a matrix -----------------------------------------------------------------------------------------------
def test_leading_directions_recover_known_eigenvectors():
    Q, _ = np.linalg.qr(RNG.normal(size=(6, 6)))
    B = Q @ np.diag([0.9, -0.4, 0.2, 0.1, 0.05, 0.01]) @ Q.T
    (v1, v2), w = operators.leading_directions(B, "eig2")
    assert np.isclose(abs(v1 @ Q[:, 0]), 1.0) and np.isclose(abs(v2 @ Q[:, 1]), 1.0) and np.isclose(w[0].real, 0.9)


def test_row_svd_orientation_and_rank_one_share():
    u, v = angles.unit(RNG.normal(size=4)), angles.unit(RNG.normal(size=25))
    M = 0.8 * np.outer(u, v)
    m_hat = angles.unit(RNG.normal(size=14))
    u1, s, v1 = operators.row_svd(M, m_hat)
    assert v1[:14] @ m_hat >= 0 and np.isclose(s[0], 0.8) and np.allclose(np.outer(u1, v1) * s[0], M)
    c, X = RNG.normal(size=300), RNG.normal(size=(25, 300))
    assert np.isclose(operators.output_share(M, c, X, np.ones(300, bool)), 1.0)  # a rank-one block puts all its output on u_1


def test_block_profile_sums_to_one():
    pi = operators.block_profile(RNG.normal(size=(27, 27)))
    assert pi.shape == (9,) and np.isclose(pi.sum(), 1.0) and (pi > 0).all()


def test_level_form_is_one_for_an_exact_relation():
    bounds = np.array([0, 200, 400])
    c = RNG.normal(size=400) * (RNG.random(400) < 0.5)
    sg = RNG.normal(size=400)
    rs, med, pooled, _, _ = operators.level_form(c, sg, 2.0 * c * sg + 1.0, np.ones(400, bool), bounds)
    assert np.allclose(rs, 1.0) and np.isclose(med, 1.0) and np.isclose(pooled, 1.0)


def test_rigid_rotation_of_a_rotated_pose():
    pose = RNG.normal(size=(7, 2)) * 50
    theta = np.radians(10.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    disp = (pose - pose[3]) @ R.T + pose[3] - pose  # a rotation about the neck (index 3)
    r = operators.rigid_rotation(pose, disp)
    assert r["r2_free"] > 0.99 and r["angle_deg"] > 0 and r["pivot_px"] < 1e-9


# ---- action prediction on a synthetic operator ------------------------------------------------------------------------------------
def test_action_prediction_recovers_a_planted_direction():
    Q, _ = np.linalg.qr(RNG.normal(size=(6, 6)))
    B = Q @ np.diag([0.95, 0.3, 0.2, 0.1, 0.05, 0.01]) @ Q.T
    T = 2000
    c = RNG.normal(size=T) * (RNG.random(T) < 0.4)
    XI = RNG.normal(size=(6, T)) * 0.1
    XO = XI + np.outer(Q[:, 0], np.sign(c)) * 0.5  # the positive phase moves along +v_1, the negative along -v_1
    ph = ap.phases(B, "eig1", c, XI, XO, np.ones(T, bool), 0.0)
    assert ph["+"]["cos"] > 0.95 and ph["-"]["cos"] > 0.95


# ---- geometry ------------------------------------------------------------------------------------------------------------------
def test_angles_and_page_coordinates():
    assert np.isclose(angles.line_angle(np.array([1.0, 0]), np.array([-1.0, 1])), 45.0)
    assert angles.wrap_deg(190) == -170 and angles.line_distance_deg(10, 190) == 0
    v = np.arange(14.0)
    assert np.allclose(angles.to_page(v), angles.points_to_page(v.reshape(7, 2)))
    assert list(configuration.heading_group(np.radians([0, 90, 180, -90]))) == [0, 1, 2, 3]


def test_angular_velocity_wraps_and_is_positive_to_the_left():
    h = np.radians([179.0, -179.0, -178.0, 178.0])  # +2, +1, -4 deg per frame across the +-180 cut
    assert np.allclose(angles.angular_velocity(h, fps=30.0), [60.0, 30.0, -120.0])


# ---- timecourse: bouts, pulses, events -------------------------------------------------------------------------------------------
def test_bouts_need_length_and_a_clean_window():
    lab = np.zeros(300, int)
    lab[100:130] = 2  # 30 transitions
    lab[200:210] = 2  # too short
    pres = np.ones(300, bool)
    assert timecourse.bouts(lab, pres, 2) == [(100, 130)]
    pres[185] = False  # inside the +/- 2 s window of the first bout
    assert timecourse.bouts(lab, pres, 2) == []


def test_average_and_majority_side():
    A = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0], [5.0, 6.0, 9.0]])
    m = timecourse.average(A)
    assert m["mean"] == [3.0, 4.0, 7.0] and np.isclose(m["sem"][0], 2 / np.sqrt(3)) and np.isclose(m["sem"][2], np.std([5, 9], ddof=1) / np.sqrt(2))
    bearing = np.array([0.3, 0.2, -0.1, 0.4, -0.2, -0.3])
    assert timecourse.majority_side(bearing, 0, 4) == 1 and timecourse.majority_side(bearing, 2, 6) == -1
    assert timecourse.majority_side(bearing, 1, 3) == 0  # a tie


def test_gate_times():
    c4 = -np.ones(300)
    c4[85:150] = 0.0  # the gate closes 15 transitions before onset 100 and reopens 20 after offset 130
    g = timecourse.gate(c4, 100, 130)
    assert np.isclose(g["close"], -15 / 30) and np.isclose(g["reopen"], 20 / 30) and g["closed_all"]


def test_pulses_trough_to_trough():
    t = np.arange(200)
    c = np.clip(np.sin(2 * np.pi * t / 18), 0, None) * 0.2  # one pulse every 0.6 s, silent half the time
    p = timecourse.pulses(c, np.ones(200, bool))
    assert p and all(np.isclose((b - a) / 30, 0.6) and c[pk] == c[a:b + 1].max() for a, pk, b in p)
    ph = timecourse.landmark_phase(*p[0])
    assert ph[0] == 0 and ph[-1] == 1 and ph[p[0][1] - p[0][0]] == 0.5


def test_events_need_a_peak_and_the_frame_set():
    c = np.zeros(100)
    c[40:45] = [0.01, 0.06, 0.2, 0.05, 0.01]
    c[70:72] = [0.02, 0.03]  # below the peak threshold
    inside = np.ones(100, bool)
    assert timecourse.events(c, inside, inside) == [(40, 45, 42)]
    inside[44] = False
    assert timecourse.events(c, inside, np.ones(100, bool)) == []


# ---- decoding ------------------------------------------------------------------------------------------------------------------
def test_greedy_minimum_order_and_tie_rule():
    def ladder(per_op):
        ev = lambda ops: (np.mean([per_op[o] for o in ops], 0), np.ones(3))
        return decoding.greedy_minimum(ev, candidates=tuple(per_op), first=10)
    spread = {2: np.full(3, 0.70), 3: np.array([0.45, 0.55, 0.65]), 10: np.full(3, 0.56)}  # f_10 within one s.d. of f_3
    rungs, note = ladder(spread)
    assert [g["op"] for g in rungs] == [10, 3, 2] and note
    clear = {2: np.full(3, 0.70), 3: np.full(3, 0.40), 10: np.full(3, 0.56)}  # f_3 clearly lowest: no tie
    rungs, note = ladder(clear)
    assert [g["op"] for g in rungs] == [3, 10, 2] and note is None

if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_")]
    for name, f in tests:
        f()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
