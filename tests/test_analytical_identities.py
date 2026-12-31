"""Closed-form analytical identity tests for Basel III FRTB-IMA (BCBS MAR30-33)."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from silicon.oracle import run_oracle
from silicon.protocol import BatchConfig, DeskInput, run_binary

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "frtbima_arm64"
C_BIN = ROOT / "baselines" / "c" / "frtbima_c"


def _make_blank_desk(
    w: int,
    h: int,
    n_nmrf: int = 0,
    m: int = 1,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(12345)
    pnl = rng.normal(0.0, 1.0, size=w)
    return {
        "full_curr_pnl": np.zeros((5, w), dtype=np.float64),
        "red_curr_pnl": np.zeros((5, w), dtype=np.float64),
        "red_hist_pnl": np.zeros((5, h), dtype=np.float64),
        "class_es": np.zeros(5, dtype=np.float64),
        "nmrf_lh_days": np.zeros(n_nmrf, dtype=np.float64),
        "nmrf_pnl": np.zeros((n_nmrf, m), dtype=np.float64),
        "hpl": pnl.copy(),
        "rtpl": pnl.copy(),
        "bt_pnl": pnl.copy(),
        "bt_var": np.full(w, 100.0, dtype=np.float64),
        "bt_es": np.full(w, 120.0, dtype=np.float64),
    }


@pytest.mark.parametrize(
    ("active_buckets", "expected_factor"),
    [
        (1, 1.0),              # Pure 10-day factor: sqrt(1)
        (2, math.sqrt(2.0)),   # Pure 20-day factor: sqrt(1 + 1)
        (3, 2.0),              # Pure 40-day factor: sqrt(1 + 1 + 2)
        (4, math.sqrt(6.0)),   # Pure 60-day factor: sqrt(1 + 1 + 2 + 2)
        (5, math.sqrt(12.0)),  # Pure 120-day factor: sqrt(1 + 1 + 2 + 2 + 6)
    ],
)
def test_mar33_liquidity_horizon_cascade_exact_factors(
    active_buckets: int, expected_factor: float
) -> None:
    """BCBS MAR33.4 identity: identical shock across buckets 1..j scales ES by sqrt(LH_j / 10)."""
    w = 250
    cfg = BatchConfig(window_len=w, hist_len=w)
    fields = _make_blank_desk(w, w)
    # Construct exact known tail: 6 losses of 10.0, 7th loss of 6.0, rest 0.0
    # m = 0.025 * 250 = 6.25 => k = 6, w_frac = 0.25
    # Exact ES_10 = (6 * 10.0 + 0.25 * 6.0) / 6.25 = 61.5 / 6.25 = 9.84
    base_pnl = np.zeros(w, dtype=np.float64)
    base_pnl[:6] = -10.0
    base_pnl[6] = -6.0
    expected_es10 = 9.84

    for j in range(active_buckets):
        fields["full_curr_pnl"][j] = base_pnl
        fields["red_curr_pnl"][j] = base_pnl
        fields["red_hist_pnl"][j] = base_pnl

    desk = DeskInput(**fields)
    for out in (run_oracle(cfg, [desk]), run_binary(ARM_BIN, cfg, [desk]), run_binary(C_BIN, cfg, [desk])):
        r = out.desks[0]
        assert r.es_fc_buckets[0] == pytest.approx(expected_es10, rel=0, abs=1e-13)
        assert r.es_fc == pytest.approx(expected_es10 * expected_factor, rel=0, abs=1e-12)
        assert r.es_scaled == pytest.approx(expected_es10 * expected_factor, rel=0, abs=1e-12)
        assert r.fc_rc_ratio == pytest.approx(1.0, rel=0, abs=1e-14)


def test_mar33_stress_window_detection_scaling_and_imcc() -> None:
    """Stress window search locates exact spike index; MAR33.5 scaling and MAR33.15 IMCC match."""
    w, h = 250, 600
    cfg = BatchConfig(window_len=w, hist_len=h, stress_stride=5)
    fields = _make_blank_desk(w, h)

    # Current full ES_10 = 20.0, current reduced ES_10 = 16.0 => ratio = 1.25
    fields["full_curr_pnl"][0, :10] = -20.0
    fields["red_curr_pnl"][0, :10] = -16.0
    # History baseline ES_10 = 10.0 everywhere, except severe spike of 50.0 at days [210..219]
    # Window [s, s+250) first covers ALL 10 spike days at s=0..210; make spike at [300..309]
    # so earliest window containing all 10 spike days with stride=5 is s = 60 (60+250 = 310)!
    fields["red_hist_pnl"][0, :] = -1.0
    fields["red_hist_pnl"][0, 300:310] = -50.0
    # Constrained asset class ES sum = 100.0 => IMCC = 0.5 * (50 * 1.25) + 0.5 * 100 = 81.25
    fields["class_es"] = np.array([20.0, 20.0, 20.0, 20.0, 20.0], dtype=np.float64)

    desk = DeskInput(**fields)
    for out in (run_oracle(cfg, [desk]), run_binary(ARM_BIN, cfg, [desk]), run_binary(C_BIN, cfg, [desk])):
        r = out.desks[0]
        assert r.stress_start_idx == 60
        assert r.es_rs == pytest.approx(50.0, abs=1e-12)
        assert r.fc_rc_ratio == pytest.approx(1.25, abs=1e-13)
        assert r.es_scaled == pytest.approx(62.5, abs=1e-12)
        assert r.imcc == pytest.approx(81.25, abs=1e-12)


def test_mar33_degenerate_all_profit_and_zero_reduced_es() -> None:
    """All-gain portfolio floors bucket ES at 0.0; zero reduced ES sets ratio=0.0 safely."""
    w = 250
    cfg = BatchConfig(window_len=w, hist_len=w)
    fields = _make_blank_desk(w, w)
    fields["full_curr_pnl"][:, :] = +5.0  # pure gains
    fields["red_curr_pnl"][:, :] = +3.0
    fields["red_hist_pnl"][:, :] = +2.0
    desk = DeskInput(**fields)

    for out in (run_oracle(cfg, [desk]), run_binary(ARM_BIN, cfg, [desk]), run_binary(C_BIN, cfg, [desk])):
        r = out.desks[0]
        assert r.es_fc == 0.0
        assert r.es_rc == 0.0
        assert r.es_rs == 0.0
        assert r.fc_rc_ratio == 0.0
        assert r.imcc == 0.0


def test_mar33_nmrf_ses_identities_and_20d_floor() -> None:
    """BCBS MAR33.16-17 NMRF SES: 20d LH floor, zero-corr idiosyncratic buckets, rho=0.6 bucket."""
    # 2 idio credit (3, 4 => L2=5), 2 idio equity (6, 8 => L2=10), 4 non-idio all equal to 10.0
    # Non-idio: sqrt(0.36 * 40^2 + 0.64 * 400) = sqrt(576 + 256) = sqrt(832)
    # MAR33.17 adds the three charges: 5 + 10 + sqrt(832)
    w = 250
    cfg = BatchConfig(
        window_len=w,
        hist_len=w,
        n_nmrf_idio_cr=2,
        n_nmrf_idio_eq=2,
        n_nmrf_other=4,
        nmrf_scenarios=1,
    )
    fields = _make_blank_desk(w, w, n_nmrf=8, m=1)
    # Use lh=0 (pre-scaled) for cr & eq, and test lh floor on non-idio:
    # factor 0..3 of other: lh = [10 (floored to 20 -> sqrt(2)), 20 (-> sqrt(2)), 40 (-> 2.0), 0 (-> 1.0)]
    # adjust raw losses so post-scaling each equals exactly 10.0!
    fields["nmrf_lh_days"] = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 40.0, 0.0], dtype=np.float64)
    fields["nmrf_pnl"] = np.array(
        [
            [-3.0],
            [-4.0],
            [-6.0],
            [-8.0],
            [-10.0 / math.sqrt(2.0)],
            [-10.0 / math.sqrt(2.0)],
            [-5.0],
            [-10.0],
        ],
        dtype=np.float64,
    )
    desk = DeskInput(**fields)
    for out in (run_oracle(cfg, [desk]), run_binary(ARM_BIN, cfg, [desk]), run_binary(C_BIN, cfg, [desk])):
        r = out.desks[0]
        assert r.ses_idio_cr == pytest.approx(5.0, abs=1e-13)
        assert r.ses_idio_eq == pytest.approx(10.0, abs=1e-13)
        assert r.ses_other == pytest.approx(math.sqrt(832.0), abs=1e-12)
        assert r.ses_total == pytest.approx(15.0 + math.sqrt(832.0), abs=1e-12)


def test_mar32_plat_identities_ties_and_zones() -> None:
    """BCBS MAR32.34-42 PLAT: exact Spearman, KS, tie midranks, constant-series NaN -> Red."""
    w = 250
    cfg = BatchConfig(window_len=w, hist_len=w)
    # Exact binary half-integers so -base is bit-identical to base[::-1] (zero IEEE-754 linspace asymmetry)
    base = np.arange(w, dtype=np.float64) - 0.5 * (w - 1)

    # Desk 0: identical -> Spearman = 1.0, KS = 0.0, Green (0)
    d0 = _make_blank_desk(w, w)
    d0["hpl"] = base.copy()
    d0["rtpl"] = base.copy()

    # Desk 1: exact negation -> Spearman = -1.0, KS = 0.0 (symmetric!), Red (2)
    d1 = _make_blank_desk(w, w)
    d1["hpl"] = base.copy()
    d1["rtpl"] = -base.copy()

    # Desk 2: constant HPL -> Spearman = NaN, Red (2)
    d2 = _make_blank_desk(w, w)
    d2["hpl"] = np.full(w, 3.14, dtype=np.float64)
    d2["rtpl"] = base.copy()

    # Desk 3: heavy ties (only 5 distinct values)
    d3 = _make_blank_desk(w, w)
    d3["hpl"] = np.repeat(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), 50)
    d3["rtpl"] = np.roll(d3["hpl"], 15)

    # Desk 4: Amber zone via KS = 0.10 (strictly identical rank order so Spearman = 1.0, shift distribution)
    # Shift RTPL by +2.0 so order is identical (Spearman = 1.0), and check exact KS shift
    d4 = _make_blank_desk(w, w)
    d4["hpl"] = np.arange(w, dtype=np.float64)
    d4["rtpl"] = np.arange(w, dtype=np.float64) + 25.0  # exact KS = 25 / 250 = 0.10 (Amber!)

    desks = [DeskInput(**d) for d in (d0, d1, d2, d3, d4)]
    out_py = run_oracle(cfg, desks)
    out_arm = run_binary(ARM_BIN, cfg, desks)
    out_c = run_binary(C_BIN, cfg, desks)

    for out in (out_py, out_arm, out_c):
        assert out.desks[0].pla_spearman == pytest.approx(1.0, abs=1e-14)
        assert out.desks[0].pla_ks == 0.0
        assert out.desks[0].pla_zone == 0

        assert out.desks[1].pla_spearman == pytest.approx(-1.0, abs=1e-14)
        assert out.desks[1].pla_ks == 0.0
        assert out.desks[1].pla_zone == 2

        assert math.isnan(out.desks[2].pla_spearman)
        assert out.desks[2].pla_zone == 2

        assert out.desks[3].pla_spearman == pytest.approx(out_py.desks[3].pla_spearman, abs=1e-13)
        assert out.desks[3].pla_ks == pytest.approx(out_py.desks[3].pla_ks, abs=1e-14)

        assert out.desks[4].pla_spearman == pytest.approx(1.0, abs=1e-14)
        assert out.desks[4].pla_ks_num == 25
        assert out.desks[4].pla_ks == pytest.approx(0.10, abs=1e-15)
        assert out.desks[4].pla_zone == 1  # Amber: 0.09 <= KS <= 0.12


def test_mar32_backtesting_kupiec_christoffersen_acerbi_and_multipliers() -> None:
    """Verify exact Basel MAR32.9 multiplier table, Kupiec POF, Christoffersen IND/CC, Acerbi Z1/Z2."""
    w = 250
    p = 0.01
    cfg = BatchConfig(window_len=w, hist_len=w, var_alpha=1.0 - p)

    expected_mult = {0: 1.50, 4: 1.50, 5: 1.70, 6: 1.76, 7: 1.83, 8: 1.88, 9: 1.92, 10: 2.00, 15: 2.00}
    desks = []
    counts = list(expected_mult.keys())
    for cnt in counts:
        f = _make_blank_desk(w, w)
        f["bt_pnl"] = np.full(w, 1.0, dtype=np.float64)
        f["bt_var"] = np.full(w, 5.0, dtype=np.float64)
        f["bt_es"] = np.full(w, 10.0, dtype=np.float64)
        # Place `cnt` breaches spaced out (at 2, 12, 22, ...) with exact loss = 10.0 == ES (Z1 = 0.0!)
        for k in range(cnt):
            f["bt_pnl"][2 + k * 10] = -10.0
        desks.append(DeskInput(**f))

    # Also test x == W (all breaches) and clustered breaches (5 consecutive days)
    f_all = _make_blank_desk(w, w)
    f_all["bt_pnl"] = np.full(w, -20.0, dtype=np.float64)  # loss = 2 * ES => Z1 = -1.0
    f_all["bt_var"] = np.full(w, 5.0, dtype=np.float64)
    f_all["bt_es"] = np.full(w, 10.0, dtype=np.float64)
    desks.append(DeskInput(**f_all))

    f_clust = _make_blank_desk(w, w)
    f_clust["bt_pnl"] = np.full(w, 1.0, dtype=np.float64)
    f_clust["bt_var"] = np.full(w, 5.0, dtype=np.float64)
    f_clust["bt_es"] = np.full(w, 10.0, dtype=np.float64)
    f_clust["bt_pnl"][50:55] = -15.0  # 5 consecutive breaches -> high Christoffersen IND LR!
    desks.append(DeskInput(**f_clust))

    out_py = run_oracle(cfg, desks)
    out_arm = run_binary(ARM_BIN, cfg, desks)
    out_c = run_binary(C_BIN, cfg, desks)

    for out in (out_py, out_arm, out_c):
        for i, cnt in enumerate(counts):
            r = out.desks[i]
            assert r.bt_exceptions == cnt
            assert r.bt_multiplier == pytest.approx(expected_mult[cnt], abs=1e-15)
            assert r.bt_zone == (0 if cnt <= 4 else (1 if cnt <= 9 else 2))
            if cnt == 0:
                assert r.kupiec_lr == pytest.approx(-2.0 * w * math.log(1.0 - p), abs=1e-12)
                assert r.christoffersen_ind_lr == 0.0
                assert math.isnan(r.acerbi_z1)
                assert r.acerbi_z2 == pytest.approx(1.0, abs=1e-14)
            else:
                assert r.acerbi_z1 == pytest.approx(0.0, abs=1e-14)
                assert r.acerbi_z2 == pytest.approx(1.0 - cnt / (w * p), abs=1e-13)
            assert r.christoffersen_cc_lr == pytest.approx(r.kupiec_lr + r.christoffersen_ind_lr, abs=1e-13)

        r_all = out.desks[-2]
        assert r_all.bt_exceptions == w
        assert r_all.kupiec_lr == pytest.approx(-2.0 * w * math.log(p), abs=1e-11)
        assert r_all.christoffersen_ind_lr == 0.0
        assert r_all.acerbi_z1 == pytest.approx(-1.0, abs=1e-14)

        r_spaced5 = out.desks[counts.index(5)]
        r_clust5 = out.desks[-1]
        assert r_clust5.bt_exceptions == 5
        assert r_clust5.bt_n11 == 4
        assert r_clust5.christoffersen_ind_lr > r_spaced5.christoffersen_ind_lr + 20.0
        assert r_clust5.acerbi_z1 == pytest.approx(-0.5, abs=1e-14)
