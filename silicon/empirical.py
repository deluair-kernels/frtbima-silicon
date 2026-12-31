"""Construct and evaluate industry portfolios from dated decimal returns."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import chi2

from silicon.protocol import BatchConfig, DeskInput, DeskResult, result_to_dict, run_binary, validate_values

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ff49_daily.csv.gz"
CALIBRATION = 500
WINDOW = 250
HORIZONS = (10, 20, 40, 60, 120)
MISSING = {"", ".", "na", "n/a", "nan", "null", "nd"}


@dataclass
class Panel:
    dates: list[str]
    names: list[str]
    returns: np.ndarray
    dropped: list[str]


def load_panel(path: Path) -> Panel:
    """Read wide CSV or JSON records, excluding incomplete sessions across the entire panel."""
    opener = gzip.open if path.suffix == ".gz" else open
    rows, dates, dropped = [], [], []
    previous = ""
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        if ".json" in path.suffixes:
            records = json.load(stream)
            if not isinstance(records, list) or not records or not isinstance(records[0], dict):
                raise ValueError("expected a JSON array of date and return objects")
            fields = list(records[0])
        else:
            records = csv.DictReader(stream)
            fields = records.fieldnames or []
        names = [name for name in fields if name != "date"]
        if "date" not in fields or len(set(fields)) != len(fields) or any(not n.strip() for n in names):
            raise ValueError("require date and distinct nonempty return series names")
        if len(names) < 5:
            raise ValueError("require at least five return series")
        for record in records:
            if not isinstance(record, dict) or record.keys() != set(fields):
                raise ValueError("inconsistent columns")
            date = dt.date.fromisoformat(str(record["date"])).isoformat()
            if date <= previous:
                raise ValueError(f"{date}: dates must be unique and ascending")
            previous = date
            values = []
            for name in names:
                raw = record[name]
                value = math.nan if str(raw).strip().lower() in MISSING or raw is None else float(raw)
                if value in (-99.99, -999, -0.9999, -9.99):
                    value = math.nan
                if math.isinf(value) or value < -1:
                    raise ValueError(f"{date}: invalid simple return in {name}")
                values.append(value)
            if any(math.isnan(v) for v in values):
                dropped.append(date)
                continue
            dates.append(date)
            rows.append(values)
    if len(dates) < CALIBRATION + WINDOW + 9:
        raise ValueError("need at least 759 complete sessions")
    return Panel(dates, names, np.asarray(rows), dropped)


def _fit(x, y, dates, inference):
    # Least-norm projections remain defined for collinear baskets.
    beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    info = {"rank": int(rank), "singular_values": singular.tolist(), "coefficients": beta.tolist()}
    if inference and rank < x.shape[1]:
        info["standard_errors"] = None
    if not inference or rank < x.shape[1]:
        return beta, info
    n = len(x)
    inv = np.linalg.pinv(x)
    residuals = y - x @ beta
    leverage = np.einsum("ij,ji->i", x, inv)
    if np.any(1 - leverage <= 1e-12):
        raise ValueError("unit leverage prevents HC2/HC3 inference")
    # Each column is one response. Work directly with coefficient influences.
    scores = inv[:, :, None] * residuals
    hc0 = np.sum(scores**2, axis=1)
    variance = {"HC0": hc0, "HC1": hc0 * n / (n - rank)}
    for power in (1, 2):
        variance[f"HC{power + 1}"] = (scores**2 / (1 - leverage[:, None]) ** power).sum(axis=1)
    hac = hc0.copy()
    for lag in range(1, 10):
        hac += 2 * (1 - lag / 10) * (scores[:, lag:] * scores[:, :-lag]).sum(axis=1)
    variance["HAC9"] = hac
    months = np.array([d[:7] for d in dates])
    groups = np.unique(months)
    g = len(groups)
    cr1, cr2, cr3 = (np.zeros_like(beta) for _ in range(3))
    for month in groups:
        idx = months == month
        bread = inv[:, idx]
        eig, vec = np.linalg.eigh(np.eye(idx.sum()) - x[idx] @ bread)
        if eig.min() <= 1e-12:
            raise ValueError("singular cluster leverage")
        err = residuals[idx]
        cr1 += (bread @ err) ** 2
        cr2 += (bread @ vec @ ((vec.T @ err) / np.sqrt(eig[:, None]))) ** 2
        cr3 += (bread @ vec @ ((vec.T @ err) / eig[:, None])) ** 2
    variance.update(CRV1=cr1 * g / (g - 1) * (n - 1) / (n - rank), CRV2=cr2, CRV3=cr3 * (g - 1) / g)
    rng = np.random.default_rng(0)
    estimates = []
    for _ in range(499):
        index = (rng.integers(n, size=(n // 10, 1)) + np.arange(10)).ravel() % n
        b, _, r, _ = np.linalg.lstsq(x[index], y[index], rcond=None)
        if r != rank:
            raise ValueError("rank changed in bootstrap sample")
        estimates.append(b)
    variance["block_bootstrap"] = np.var(estimates, axis=0, ddof=1)
    info["standard_errors"] = {key: np.sqrt(v).tolist() for key, v in variance.items()}
    return beta, info


def _forecasts(daily, confidence):
    # Each of the last W sessions uses only its W preceding returns.
    sample = sliding_window_view(-daily[-2 * WINDOW : -1], WINDOW)
    losses = np.sort(sample, axis=1)[:, ::-1]
    mass = WINDOW * (1 - confidence)
    k = int(mass)
    return losses[:, math.ceil(mass) - 1], (losses[:, :k].sum(axis=1) + (mass - k) * losses[:, k]) / mass


def _worst_period(residual):
    windows = sliding_window_view(residual, WINDOW)
    tail = np.partition(windows, 6, axis=1)[:, :7]
    tail.sort(axis=1)
    index = int(np.argmin(tail[:, :6].sum(axis=1) + 0.25 * tail[:, 6]))
    return windows[index], index


def build_book(panel: Panel, focus=None, inference=False):
    returns = panel.returns
    train = returns[:CALIBRATION]
    order = np.argsort(train.std(axis=0), kind="stable")
    moves = np.prod(1 + sliding_window_view(returns[CALIBRATION:], 10, axis=0), axis=2) - 1
    cfg = BatchConfig(WINDOW, len(moves), n_nmrf_other=2, nmrf_scenarios=WINDOW)
    desks, metadata = [], {}
    for i, name in enumerate(panel.names):
        if focus is not None and name != focus:
            continue
        groups = [[i], *np.array_split(order[order != i], 4)]
        weights = np.zeros((len(panel.names), 5))
        for j, group in enumerate(groups):
            weights[group, j] = (0.5 if j == 0 else 0.125) / len(group)
        daily = returns @ weights
        scenarios = moves @ weights
        beta, info = _fit(
            daily[:CALIBRATION, 2:], daily[:CALIBRATION, :2], panel.dates[:CALIBRATION], inference
        )
        reduced = scenarios.copy()
        reduced[:, :2] = scenarios[:, 2:] @ beta
        full_lh = np.cumsum(scenarios[-WINDOW:, ::-1], axis=1)[:, ::-1].T.copy()
        hist = np.cumsum(reduced[:, ::-1], axis=1)[:, ::-1].T.copy()
        factors, starts = zip(
            *(_worst_period(scenarios[:, j] - reduced[:, j]) for j in range(2)), strict=True
        )
        hpl = daily.sum(axis=1)
        peer = daily[-WINDOW:, 2:]
        rtpl = peer.sum(axis=1) + (peer @ beta).sum(axis=1)
        var, es = _forecasts(hpl, cfg.var_alpha)
        var975, _ = _forecasts(hpl, 0.975)
        info["exceptions_975"] = int(np.sum(-hpl[-WINDOW:] > var975))
        info["residual_stress_starts"] = [panel.dates[CALIBRATION + 9 + j] for j in starts]
        metadata[name] = info
        desks.append(
            DeskInput(
                full_lh,
                hist[:, -WINDOW:],
                hist,
                np.zeros(5),
                np.array(HORIZONS[:2]),
                np.stack(factors),
                hpl[-WINDOW:],
                rtpl,
                hpl[-WINDOW:],
                var,
                es,
            )
        )
    if not desks:
        raise ValueError(f"unknown industry {focus}")
    validate_values(desks)
    return cfg, desks, metadata


def describe(panel: Panel, name: str, result: DeskResult, info: dict):
    start = CALIBRATION + 9 + result.stress_start_idx
    record = {
        k: None if isinstance(v, float) and math.isnan(v) else v for k, v in result_to_dict(result).items()
    }
    return dict(
        industry=name,
        **record,
        **info,
        stress_first_end=panel.dates[start],
        stress_last_end=panel.dates[start + WINDOW - 1],
        exceeds_desk_limit=result.bt_exceptions > 12 or info["exceptions_975"] > 30,
        kupiec_p=chi2.sf(result.kupiec_lr, 1),
        independence_p=chi2.sf(result.christoffersen_ind_lr, 1),
        conditional_coverage_p=chi2.sf(result.christoffersen_cc_lr, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="?", type=Path, default=DATA)
    parser.add_argument("--industry")
    parser.add_argument("--inference", action="store_true", help="include coefficient standard errors")
    args = parser.parse_args()
    panel = load_panel(args.panel)
    cfg, desks, meta = build_book(panel, args.industry, args.inference)
    out = run_binary(ROOT / "dist/frtbima_arm64", cfg, desks)
    records = [describe(panel, name, r, meta[name]) for name, r in zip(meta, out.desks, strict=True)]
    print(
        json.dumps(
            {"as_of": panel.dates[-1], "dropped": panel.dropped, "desks": records}, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
