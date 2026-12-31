"""Independent Python / NumPy / SciPy reference oracle for Basel III FRTB-IMA (BCBS MAR30-33).

Used as the ground-truth mathematical verifier for both the raw ARM64+NEON Mach-O engine
and the symmetric C -O3 baseline, and as the Python/SciPy benchmark baseline.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats

from silicon.protocol import BatchConfig, BatchOutput, DeskInput, DeskResult, validate_config, validate_values

# BCBS MAR33.4 incremental liquidity-horizon variance weights:
# LH = [10, 20, 40, 60, 120] => (LH_j - LH_{j-1}) / 10 = [1, 1, 2, 2, 6]
LH_WEIGHTS = np.array([1.0, 1.0, 2.0, 2.0, 6.0], dtype=np.float64)

# BCBS MAR32.9 Table 1: Backtesting plus-factors for 250-day 99% VaR exceptions
# Base multiplier = 1.50; plus factor for 5..9 exceptions, capped at 0.50 for >= 10
MAR33_PLUS_FACTOR = {
    0: 0.00,
    1: 0.00,
    2: 0.00,
    3: 0.00,
    4: 0.00,
    5: 0.20,
    6: 0.26,
    7: 0.33,
    8: 0.38,
    9: 0.42,
}


def compute_es_acerbi_tasche(pnl: np.ndarray, alpha: float) -> float:
    """Exact Acerbi-Tasche (2002) discrete Expected Shortfall at confidence level alpha.

    Input `pnl` has negative values for losses; returns non-negative loss ES = max(0, ES_alpha).
    """
    n = pnl.shape[0]
    losses = np.sort(-pnl)[::-1]  # descending losses L_(0) >= L_(1) >= ... >= L_(n-1)
    m = (1.0 - alpha) * n
    k = min(n - 1, int(math.floor(m)))
    if k <= 0:
        es = float(losses[0])
    else:
        w = m - k
        tail_sum = float(np.sum(losses[:k])) + w * float(losses[k])
        es = tail_sum / m
    return es if es > 0.0 else 0.0


def compute_lh_es(buckets_pnl: np.ndarray, alpha: float) -> tuple[float, tuple[float, ...]]:
    """BCBS MAR33.4 liquidity-horizon-adjusted Expected Shortfall across 5 buckets."""
    b_es = [compute_es_acerbi_tasche(buckets_pnl[j], alpha) for j in range(5)]
    acc = (
        b_es[0] * b_es[0]
        + 1.0 * b_es[1] * b_es[1]
        + 2.0 * b_es[2] * b_es[2]
        + 2.0 * b_es[3] * b_es[3]
        + 6.0 * b_es[4] * b_es[4]
    )
    return math.sqrt(acc), tuple(b_es)


def _xlogx_ratio(k: int, n: int) -> float:
    if k <= 0 or n <= 0:
        return 0.0
    return k * math.log(k / n)


def eval_desk_oracle(cfg: BatchConfig, desk: DeskInput) -> DeskResult:
    """Evaluate all 4 Basel III FRTB-IMA (MAR30-33) modules for a single desk using NumPy/SciPy."""
    w = cfg.window_len
    stride = cfg.stress_stride
    alpha_es = cfg.es_alpha
    p_var = 1.0 - cfg.var_alpha

    # --- Module 1: Multi-Horizon Liquidity-Adjusted ES & Stress Window Search (MAR33.4-33.15) ---
    es_fc, es_fc_buckets = compute_lh_es(desk.full_curr_pnl, alpha_es)
    es_rc, _ = compute_lh_es(desk.red_curr_pnl, alpha_es)

    windows = np.lib.stride_tricks.sliding_window_view(desk.red_hist_pnl, w, axis=1)[:, ::stride]
    mass = (1 - alpha_es) * w
    k = min(int(mass), w - 1)
    best_es_rs = -1.0
    best_start = 0
    # Bound partition scratch for longer histories and large custom windows.
    block = max(1, 262144 // w)
    for start in range(0, windows.shape[1], block):
        sample = windows[:, start : start + block]
        if k:
            tail = np.partition(sample, k, axis=-1)[..., : k + 1]
            tail.sort(axis=-1)
            loss = -(tail[..., :k].sum(axis=-1) + (mass - k) * tail[..., k]) / mass
        else:
            loss = -sample.min(axis=-1)
        b = np.maximum(loss, 0.0) ** 2
        scores = np.sqrt((b[0] + 2 * b[2]) + (b[1] + 2 * b[3]) + 6 * b[4])
        winner = int(scores.argmax())
        if scores[winner] > best_es_rs:
            best_es_rs = float(scores[winner])
            best_start = (start + winner) * stride

    if es_rc == 0 and (es_fc > 0 or best_es_rs > 0):
        raise ValueError("cannot scale positive risk with zero reduced current ES")
    fc_rc_ratio = max(1.0, es_fc / es_rc) if es_rc > 0 else 0.0
    es_scaled = best_es_rs * fc_rc_ratio

    class_sum = float(np.sum(np.maximum(desk.class_es, 0.0)))
    imcc = (0.5 * es_scaled + 0.5 * class_sum) if class_sum > 0.0 else es_scaled

    # --- Module 2: NMRF Stress Expected Shortfall Aggregation (MAR33.16-33.18) ---
    n_cr = cfg.n_nmrf_idio_cr
    n_eq = cfg.n_nmrf_idio_eq
    n_oth = cfg.n_nmrf_other
    n_nmrf = n_cr + n_eq + n_oth

    ises = np.zeros(n_nmrf, dtype=np.float64)
    for idx in range(n_nmrf):
        raw_es = compute_es_acerbi_tasche(desk.nmrf_pnl[idx], alpha_es)
        lh = float(desk.nmrf_lh_days[idx])
        if lh > 0.0:
            lh_eff = lh if lh >= 20.0 else 20.0
            ises[idx] = raw_es * math.sqrt(lh_eff / 10.0)
        else:
            ises[idx] = raw_es

    cr_sq = float(np.sum(ises[:n_cr] ** 2)) if n_cr > 0 else 0.0
    eq_sq = float(np.sum(ises[n_cr : n_cr + n_eq] ** 2)) if n_eq > 0 else 0.0
    if n_oth > 0:
        oth = ises[n_cr + n_eq :]
        s1 = float(np.sum(oth))
        s2 = float(np.sum(oth ** 2))
        other_sq = 0.36 * s1 * s1 + 0.64 * s2
    else:
        other_sq = 0.0

    ses_idio_cr = math.sqrt(cr_sq)
    ses_idio_eq = math.sqrt(eq_sq)
    ses_other = math.sqrt(other_sq)
    ses_total = ses_idio_cr + ses_idio_eq + ses_other

    # --- Module 3: P&L Attribution Test (PLAT: Spearman + 2-Sample KS, MAR32.34-32.42) ---
    hpl = desk.hpl
    rtpl = desk.rtpl
    if np.all(hpl == hpl[0]) or np.all(rtpl == rtpl[0]):
        pla_spearman = float("nan")
    else:
        ranks = stats.rankdata(np.stack((hpl, rtpl)), axis=1) - (w + 1) / 2
        x, y = ranks
        pla_spearman = float(np.clip((x @ y) / math.sqrt((x @ x) * (y @ y)), -1, 1))

    points = np.concatenate((hpl, rtpl))
    delta = np.searchsorted(np.sort(hpl), points, side="right") - np.searchsorted(
        np.sort(rtpl), points, side="right"
    )
    pla_ks_num = int(np.abs(delta).max())
    pla_ks = pla_ks_num / w

    if math.isnan(pla_spearman) or pla_spearman < 0.70 or pla_ks > 0.12:
        pla_zone = 2  # Red
    elif pla_spearman > 0.80 and pla_ks < 0.09:
        pla_zone = 0  # Green
    else:
        pla_zone = 1  # Amber

    # --- Module 4: VaR/ES Backtesting (Kupiec POF, Christoffersen IND/CC, Acerbi-Szekely) ---
    losses_bt = -desk.bt_pnl
    breaches = (losses_bt > desk.bt_var).astype(np.int64)
    x = int(np.sum(breaches))

    if x <= 4:
        bt_zone = 0
        bt_mult = 1.50
    elif x <= 9:
        bt_zone = 1
        bt_mult = 1.50 + MAR33_PLUS_FACTOR[x]
    else:
        bt_zone = 2
        bt_mult = 2.00

    if x == 0:
        kupiec_lr = -2.0 * w * math.log(1.0 - p_var)
    elif x == w:
        kupiec_lr = -2.0 * w * math.log(p_var)
    else:
        p_hat = x / w
        kupiec_lr = 2.0 * (x * math.log(p_hat / p_var) + (w - x) * math.log((1.0 - p_hat) / (1.0 - p_var)))
    if kupiec_lr < 0.0:
        kupiec_lr = 0.0

    # First-order Markov transitions
    prev_b = breaches[:-1]
    curr_b = breaches[1:]
    n00 = int(np.sum((prev_b == 0) & (curr_b == 0)))
    n01 = int(np.sum((prev_b == 0) & (curr_b == 1)))
    n10 = int(np.sum((prev_b == 1) & (curr_b == 0)))
    n11 = int(np.sum((prev_b == 1) & (curr_b == 1)))
    t_tr = w - 1
    l0 = _xlogx_ratio(n00 + n10, t_tr) + _xlogx_ratio(n01 + n11, t_tr)
    l1 = (
        _xlogx_ratio(n00, n00 + n01)
        + _xlogx_ratio(n01, n00 + n01)
        + _xlogx_ratio(n10, n10 + n11)
        + _xlogx_ratio(n11, n10 + n11)
    )
    c_ind_lr = 2.0 * (l1 - l0)
    if c_ind_lr < 0.0:
        c_ind_lr = 0.0
    c_cc_lr = kupiec_lr + c_ind_lr

    # Acerbi-Szekely (2014) Z1 & Z2
    mask = breaches == 1
    if x > 0:
        ratio_sum = float(np.sum(losses_bt[mask] / desk.bt_es[mask]))
        acerbi_z1 = 1.0 - ratio_sum / x
    else:
        ratio_sum = 0.0
        acerbi_z1 = float("nan")
    acerbi_z2 = 1.0 - ratio_sum / (w * p_var)

    es_base_capital = imcc + ses_total
    total_ima_capital = bt_mult * imcc + ses_total

    return DeskResult(
        es_fc=es_fc,
        es_rc=es_rc,
        es_rs=best_es_rs,
        es_scaled=es_scaled,
        imcc=imcc,
        stress_start_idx=best_start,
        es_fc_buckets=(
            es_fc_buckets[0],
            es_fc_buckets[1],
            es_fc_buckets[2],
            es_fc_buckets[3],
            es_fc_buckets[4],
        ),
        fc_rc_ratio=fc_rc_ratio,
        ses_total=ses_total,
        ses_idio_cr=ses_idio_cr,
        ses_idio_eq=ses_idio_eq,
        ses_other=ses_other,
        pla_spearman=pla_spearman,
        pla_ks=pla_ks,
        pla_zone=pla_zone,
        pla_ks_num=pla_ks_num,
        bt_exceptions=x,
        bt_zone=bt_zone,
        bt_multiplier=bt_mult,
        kupiec_lr=kupiec_lr,
        christoffersen_ind_lr=c_ind_lr,
        christoffersen_cc_lr=c_cc_lr,
        acerbi_z1=acerbi_z1,
        acerbi_z2=acerbi_z2,
        bt_n00=n00,
        bt_n01=n01,
        bt_n10=n10,
        bt_n11=n11,
        total_ima_capital=total_ima_capital,
        es_base_capital=es_base_capital,
    )


def run_oracle(cfg: BatchConfig, desks: list[DeskInput]) -> BatchOutput:
    """Run the Python/NumPy/SciPy reference oracle on a full desk batch."""
    validate_config(cfg, len(desks))
    validate_values(desks)
    t0 = time.perf_counter_ns()
    results = [eval_desk_oracle(cfg, d) for d in desks]
    t1 = time.perf_counter_ns()
    return BatchOutput(
        desks=results,
        kernel_ticks=t1 - t0,
        cntfrq_hz=1_000_000_000,
        window_len=cfg.window_len,
        hist_len=cfg.hist_len,
    )
