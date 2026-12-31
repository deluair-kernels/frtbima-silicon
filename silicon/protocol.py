"""Binary wire protocol (FIMA v1) for frtbima-silicon ARM64+NEON, C -O3, and Python oracle.

All fields are little-endian and 8-byte aligned for zero-copy mmap access on Apple Silicon.
"""

from __future__ import annotations

import dataclasses
import pathlib
import struct
import subprocess
import tempfile
from typing import Any

import numpy as np

INPUT_MAGIC = b"FRTBIMA1"
OUTPUT_MAGIC = b"FRTBIMO1"
PROTOCOL_VERSION = 1
INPUT_HEADER_BYTES = 64
OUTPUT_HEADER_BYTES = 64
DESK_OUTPUT_BYTES = 256

# Input header: magic(8s), version(I), flags(I), n_desks(I), window_len(I),
# hist_len(I), stress_stride(I), n_nmrf_idio_cr(I), n_nmrf_idio_eq(I),
# n_nmrf_other(I), nmrf_scenarios(I), es_alpha(d), var_alpha(d)
INPUT_HEADER_FMT = "<8sIIIIIIIIII dd".replace(" ", "")
assert struct.calcsize(INPUT_HEADER_FMT) == INPUT_HEADER_BYTES

# Output header: magic(8s), version(I), n_desks(I), kernel_ticks(Q), cntfrq_hz(Q),
# window_len(Q), hist_len(Q), reserved0(Q), reserved1(Q)
OUTPUT_HEADER_FMT = "<8sIIQQQQQQ"
assert struct.calcsize(OUTPUT_HEADER_FMT) == OUTPUT_HEADER_BYTES

# Per-desk output record (32 x 8B = 256 bytes)
DESK_OUTPUT_FMT = (
    "<"
    "dddddQdddddd"  # Module 1: es_fc, es_rc, es_rs, es_scaled, imcc, stress_start_idx, b0..b4, ratio (12)
    "dddd"          # Module 2: ses_total, ses_idio_cr, ses_idio_eq, ses_other (4)
    "ddQQ"          # Module 3: pla_spearman, pla_ks, pla_zone, pla_ks_num (4)
    "QQddddddQQ"    # Module 4: bt_exc, bt_zone, bt_mult, kupiec, c_ind, c_cc, z1, z2, n00_01, n10_11 (10)
    "dd"            # Capital: total_ima_capital, es_base_capital (2)
)
assert struct.calcsize(DESK_OUTPUT_FMT) == DESK_OUTPUT_BYTES


@dataclasses.dataclass(frozen=True)
class DeskInput:
    """Single trading desk FRTB-IMA (MAR30-33) input bundle."""

    full_curr_pnl: np.ndarray  # shape (5, W) float64
    red_curr_pnl: np.ndarray   # shape (5, W) float64
    red_hist_pnl: np.ndarray   # shape (5, H) float64
    class_es: np.ndarray       # shape (5,) float64 (zeros -> single-class IMCC(C))
    nmrf_lh_days: np.ndarray   # shape (N_nmrf,) float64
    nmrf_pnl: np.ndarray       # shape (N_nmrf, M) float64
    hpl: np.ndarray            # shape (W,) float64
    rtpl: np.ndarray           # shape (W,) float64
    bt_pnl: np.ndarray         # shape (W,) float64
    bt_var: np.ndarray         # shape (W,) float64
    bt_es: np.ndarray          # shape (W,) float64


@dataclasses.dataclass(frozen=True)
class BatchConfig:
    """Global header parameters shared across all desks in a batch sweep."""

    window_len: int
    hist_len: int
    stress_stride: int = 1
    n_nmrf_idio_cr: int = 0
    n_nmrf_idio_eq: int = 0
    n_nmrf_other: int = 0
    nmrf_scenarios: int = 1
    es_alpha: float = 0.975
    var_alpha: float = 0.99

    @property
    def n_nmrf(self) -> int:
        return self.n_nmrf_idio_cr + self.n_nmrf_idio_eq + self.n_nmrf_other

    @property
    def per_desk_doubles(self) -> int:
        return 15 * self.window_len + 5 * self.hist_len + 5 + self.n_nmrf * (1 + self.nmrf_scenarios)

    @property
    def per_desk_bytes(self) -> int:
        return self.per_desk_doubles * 8


@dataclasses.dataclass(frozen=True)
class DeskResult:
    """Per-desk FRTB-IMA (MAR30-33) output record."""

    es_fc: float
    es_rc: float
    es_rs: float
    es_scaled: float
    imcc: float
    stress_start_idx: int
    es_fc_buckets: tuple[float, float, float, float, float]
    fc_rc_ratio: float
    ses_total: float
    ses_idio_cr: float
    ses_idio_eq: float
    ses_other: float
    pla_spearman: float
    pla_ks: float
    pla_zone: int
    pla_ks_num: int
    bt_exceptions: int
    bt_zone: int
    bt_multiplier: float
    kupiec_lr: float
    christoffersen_ind_lr: float
    christoffersen_cc_lr: float
    acerbi_z1: float
    acerbi_z2: float
    bt_n00: int
    bt_n01: int
    bt_n10: int
    bt_n11: int
    total_ima_capital: float
    es_base_capital: float


@dataclasses.dataclass(frozen=True)
class BatchOutput:
    """Decoded FIMA v1 output file."""

    desks: list[DeskResult]
    kernel_ticks: int
    cntfrq_hz: int
    window_len: int
    hist_len: int

    @property
    def kernel_ms(self) -> float:
        if self.cntfrq_hz <= 0:
            return 0.0
        return (self.kernel_ticks / self.cntfrq_hz) * 1000.0


def validate_config(cfg: BatchConfig, n_desks: int) -> None:
    dims = (n_desks, cfg.window_len, cfg.hist_len, cfg.stress_stride, cfg.n_nmrf_idio_cr,
            cfg.n_nmrf_idio_eq, cfg.n_nmrf_other, cfg.nmrf_scenarios)
    if any(not isinstance(x, (int, np.integer)) or not 0 <= x < 2**32 for x in dims):
        raise ValueError("FIMA dimensions must be unsigned 32-bit integers")
    if n_desks < 1:
        raise ValueError("n_desks must be >= 1")
    if cfg.window_len < 2:
        raise ValueError("window_len must be >= 2")
    if cfg.hist_len < cfg.window_len:
        raise ValueError("hist_len must be >= window_len")
    if cfg.stress_stride < 1:
        raise ValueError("stress_stride must be >= 1")
    if cfg.n_nmrf_idio_cr < 0 or cfg.n_nmrf_idio_eq < 0 or cfg.n_nmrf_other < 0:
        raise ValueError("NMRF counts must be >= 0")
    if cfg.n_nmrf > 0 and cfg.nmrf_scenarios < 1:
        raise ValueError("nmrf_scenarios must be >= 1 when n_nmrf > 0")
    if not (0.0 < 1.0 - cfg.es_alpha < 1.0):
        raise ValueError("es_alpha must lie strictly in (0, 1)")
    if not (0.0 < 1.0 - cfg.var_alpha < 1.0):
        raise ValueError("var_alpha must lie strictly in (0, 1)")


def pack_batch(cfg: BatchConfig, desks: list[DeskInput]) -> bytes:
    """Serialize a BatchConfig and list of DeskInput records into FIMA v1 binary format."""
    n_desks = len(desks)
    validate_config(cfg, n_desks)
    w = cfg.window_len
    h = cfg.hist_len
    n_nmrf = cfg.n_nmrf
    m = cfg.nmrf_scenarios

    header = struct.pack(
        INPUT_HEADER_FMT,
        INPUT_MAGIC,
        PROTOCOL_VERSION,
        0,
        n_desks,
        w,
        h,
        cfg.stress_stride,
        cfg.n_nmrf_idio_cr,
        cfg.n_nmrf_idio_eq,
        cfg.n_nmrf_other,
        m,
        float(cfg.es_alpha),
        float(cfg.var_alpha),
    )

    chunks = [header]
    for idx, d in enumerate(desks):
        fc = np.ascontiguousarray(d.full_curr_pnl, dtype="<f8")
        rc = np.ascontiguousarray(d.red_curr_pnl, dtype="<f8")
        rh = np.ascontiguousarray(d.red_hist_pnl, dtype="<f8")
        ce = np.ascontiguousarray(d.class_es, dtype="<f8")
        lh = np.ascontiguousarray(d.nmrf_lh_days, dtype="<f8")
        npnl = np.ascontiguousarray(d.nmrf_pnl, dtype="<f8")
        hpl = np.ascontiguousarray(d.hpl, dtype="<f8")
        rtpl = np.ascontiguousarray(d.rtpl, dtype="<f8")
        bp = np.ascontiguousarray(d.bt_pnl, dtype="<f8")
        bv = np.ascontiguousarray(d.bt_var, dtype="<f8")
        be = np.ascontiguousarray(d.bt_es, dtype="<f8")

        if fc.shape != (5, w):
            raise ValueError(f"desk {idx}: full_curr_pnl shape {fc.shape} != (5, {w})")
        if rc.shape != (5, w):
            raise ValueError(f"desk {idx}: red_curr_pnl shape {rc.shape} != (5, {w})")
        if rh.shape != (5, h):
            raise ValueError(f"desk {idx}: red_hist_pnl shape {rh.shape} != (5, {h})")
        if ce.shape != (5,):
            raise ValueError(f"desk {idx}: class_es shape {ce.shape} != (5,)")
        if lh.shape != (n_nmrf,):
            raise ValueError(f"desk {idx}: nmrf_lh_days shape {lh.shape} != ({n_nmrf},)")
        if npnl.shape != (n_nmrf, m):
            raise ValueError(f"desk {idx}: nmrf_pnl shape {npnl.shape} != ({n_nmrf}, {m})")
        for name, arr in (("hpl", hpl), ("rtpl", rtpl), ("bt_pnl", bp), ("bt_var", bv), ("bt_es", be)):
            if arr.shape != (w,):
                raise ValueError(f"desk {idx}: {name} shape {arr.shape} != ({w},)")

        chunks.extend(
            [
                fc.tobytes(),
                rc.tobytes(),
                rh.tobytes(),
                ce.tobytes(),
                lh.tobytes(),
                npnl.tobytes(),
                hpl.tobytes(),
                rtpl.tobytes(),
                bp.tobytes(),
                bv.tobytes(),
                be.tobytes(),
            ]
        )

    payload = b"".join(chunks)
    expected = INPUT_HEADER_BYTES + n_desks * cfg.per_desk_bytes
    assert len(payload) == expected
    return payload


def unpack_output(raw: bytes) -> BatchOutput:
    """Deserialize a FIMA v1 output buffer into BatchOutput."""
    if len(raw) < OUTPUT_HEADER_BYTES:
        raise ValueError(f"Output buffer too small: {len(raw)} bytes")
    (
        magic,
        version,
        n_desks,
        kernel_ticks,
        cntfrq_hz,
        window_len,
        hist_len,
        _res0,
        _res1,
    ) = struct.unpack_from(OUTPUT_HEADER_FMT, raw, 0)
    if magic != OUTPUT_MAGIC or version != PROTOCOL_VERSION:
        raise ValueError(f"Bad output header magic={magic!r} version={version}")
    expected = OUTPUT_HEADER_BYTES + n_desks * DESK_OUTPUT_BYTES
    if len(raw) != expected:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected}")

    results: list[DeskResult] = []
    for d in range(n_desks):
        off = OUTPUT_HEADER_BYTES + d * DESK_OUTPUT_BYTES
        vals = struct.unpack_from(DESK_OUTPUT_FMT, raw, off)
        n00_01 = vals[28]
        n10_11 = vals[29]
        results.append(
            DeskResult(
                es_fc=vals[0],
                es_rc=vals[1],
                es_rs=vals[2],
                es_scaled=vals[3],
                imcc=vals[4],
                stress_start_idx=vals[5],
                es_fc_buckets=(vals[6], vals[7], vals[8], vals[9], vals[10]),
                fc_rc_ratio=vals[11],
                ses_total=vals[12],
                ses_idio_cr=vals[13],
                ses_idio_eq=vals[14],
                ses_other=vals[15],
                pla_spearman=vals[16],
                pla_ks=vals[17],
                pla_zone=vals[18],
                pla_ks_num=vals[19],
                bt_exceptions=vals[20],
                bt_zone=vals[21],
                bt_multiplier=vals[22],
                kupiec_lr=vals[23],
                christoffersen_ind_lr=vals[24],
                christoffersen_cc_lr=vals[25],
                acerbi_z1=vals[26],
                acerbi_z2=vals[27],
                bt_n00=(n00_01 >> 32) & 0xFFFFFFFF,
                bt_n01=n00_01 & 0xFFFFFFFF,
                bt_n10=(n10_11 >> 32) & 0xFFFFFFFF,
                bt_n11=n10_11 & 0xFFFFFFFF,
                total_ima_capital=vals[30],
                es_base_capital=vals[31],
            )
        )

    return BatchOutput(
        desks=results,
        kernel_ticks=kernel_ticks,
        cntfrq_hz=cntfrq_hz,
        window_len=window_len,
        hist_len=hist_len,
    )


def validate_values(desks: list[DeskInput]) -> None:
    for i, desk in enumerate(desks):
        for field in dataclasses.fields(desk):
            if not np.isfinite(getattr(desk, field.name)).all():
                raise ValueError(f"desk {i}: nonfinite {field.name}")
        if np.any(desk.bt_es <= 0) or np.any(desk.nmrf_lh_days < 0):
            raise ValueError(f"desk {i}: require positive ES forecasts and nonnegative horizons")


def run_binary(
    binary_path: pathlib.Path | str,
    cfg: BatchConfig,
    desks: list[DeskInput],
) -> BatchOutput:
    """Pack inputs, run a FIMA v1 binary (ARM64 or C), and unpack results."""
    validate_values(desks)
    payload = pack_batch(cfg, desks)
    with tempfile.TemporaryDirectory(prefix="frtbima_") as td:
        in_p = pathlib.Path(td) / "in.bin"
        out_p = pathlib.Path(td) / "out.bin"
        in_p.write_bytes(payload)
        proc = subprocess.run(
            [str(binary_path), str(in_p), str(out_p)],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{binary_path} failed with rc={proc.returncode}: {proc.stderr.decode(errors='replace')}"
            )
        return unpack_output(out_p.read_bytes())


def generate_synthetic_portfolio(
    n_desks: int,
    cfg: BatchConfig,
    seed: int = 20260401,
) -> list[DeskInput]:
    """Generate realistic multi-desk FRTB-IMA portfolios (IR, EQ, CSR, FX, COM) for testing & benchmarks."""
    rng = np.random.default_rng(seed)
    w = cfg.window_len
    h = cfg.hist_len
    n_nmrf = cfg.n_nmrf
    m = cfg.nmrf_scenarios
    desks: list[DeskInput] = []

    lh_choices = np.array([20.0, 40.0, 60.0, 120.0], dtype=np.float64)

    for d in range(n_desks):
        # Desk scale ($1M-$25M daily vol)
        scale = 1.0 + 0.15 * (d % 15)
        # Generate correlated multi-horizon 10-day P&L shocks (Student-t fat tails df=5)
        # Reduced set explains ~85-95% of full set variation (MAR33.5 >= 75% rule)
        base_curr = rng.standard_t(df=5, size=(5, w)) * scale * np.array([[1.0], [0.85], [0.7], [0.55], [0.4]])
        idiosync_curr = rng.normal(0.0, 0.25 * scale, size=(5, w))
        full_curr_pnl = base_curr + idiosync_curr
        red_curr_pnl = base_curr * 0.92

        # Multi-year reduced history with an injected GFC/COVID-style stress regime in the middle
        red_hist_pnl = rng.standard_t(df=5, size=(5, h)) * scale * np.array([[0.9], [0.75], [0.6], [0.45], [0.35]])
        if h > w:
            stress_pos = (d * 17) % (h - w + 1)
            stress_end = min(h, stress_pos + max(40, w // 3))
            red_hist_pnl[:, stress_pos:stress_end] *= 2.3

        # Broad asset class ES values (populated on half the desks, zero on single-class desks)
        if d % 2 == 0:
            class_es = rng.uniform(1.5, 4.5, size=5) * scale
        else:
            class_es = np.zeros(5, dtype=np.float64)

        # NMRFs
        nmrf_lh_days = rng.choice(lh_choices, size=n_nmrf) if n_nmrf > 0 else np.zeros(0, dtype=np.float64)
        if n_nmrf > 0:
            nmrf_pnl = rng.standard_t(df=4, size=(n_nmrf, m)) * (0.4 * scale) - 0.15 * scale
        else:
            nmrf_pnl = np.zeros((0, m), dtype=np.float64)

        # PLA: HPL vs RTPL (mix of Green, Amber, Red desks across batch)
        hpl = rng.standard_t(df=6, size=w) * scale
        mode = d % 3
        if mode == 0:  # Green: high correlation, tight distribution
            rtpl = hpl * 0.98 + rng.normal(0.0, 0.18 * scale, size=w)
        elif mode == 1:  # Amber: moderate basis noise
            rtpl = hpl * 0.80 + rng.normal(0.0, 0.65 * scale, size=w)
        else:  # Red: shifted/mismatched risk model
            rtpl = hpl * 0.50 + rng.normal(0.45 * scale, 1.15 * scale, size=w)

        # Backtesting: daily P&L, 99% VaR forecast, 97.5%/99% ES forecast
        bt_pnl = rng.normal(0.0, scale, size=w)
        if mode == 0:  # Well-calibrated (~1% breach rate)
            bt_var = np.full(w, 2.326347874 * scale, dtype=np.float64)
            bt_es = np.full(w, 2.665214220 * scale, dtype=np.float64)
        elif mode == 1:  # Under-estimated VaR (~3% breach rate -> Amber)
            bt_var = np.full(w, 1.85 * scale, dtype=np.float64)
            bt_es = np.full(w, 2.25 * scale, dtype=np.float64)
        else:  # Poor model (~6% breach rate + clustered shock -> Red)
            bt_var = np.full(w, 1.55 * scale, dtype=np.float64)
            bt_es = np.full(w, 1.90 * scale, dtype=np.float64)
            bt_pnl[50:55] = -3.2 * scale

        desks.append(
            DeskInput(
                full_curr_pnl=full_curr_pnl,
                red_curr_pnl=red_curr_pnl,
                red_hist_pnl=red_hist_pnl,
                class_es=class_es,
                nmrf_lh_days=nmrf_lh_days,
                nmrf_pnl=nmrf_pnl,
                hpl=hpl,
                rtpl=rtpl,
                bt_pnl=bt_pnl,
                bt_var=bt_var,
                bt_es=bt_es,
            )
        )
    return desks


def result_to_dict(res: DeskResult) -> dict[str, Any]:
    return dataclasses.asdict(res)
