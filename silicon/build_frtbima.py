"""Raw Apple Silicon ARM64+NEON Mach-O generator for Basel III FRTB-IMA (BCBS MAR30-33).

Emits `dist/frtbima_arm64` directly from pure Python stdlib (zero clang, zero as, zero ld,
zero codesign, zero libc/libm imports):
  1. Module 1 (MAR33.4-15): Multi-horizon liquidity-adjusted ES (10/20/40/60/120d cascade),
     rolling stress-window search, full/reduced-set scaling, and aggregate IMCC.
  2. Module 2 (MAR33.16-18): Non-Modellable Risk Factor (NMRF) Stress ES aggregation
     (idiosyncratic credit/equity zero-correlation + rho=0.6 non-idiosyncratic NEON reduction).
  3. Module 3 (MAR32.34-42): P&L Attribution Test (PLAT), midrank Spearman correlation
     (NEON 2-wide Pearson), exact two-sample Kolmogorov-Smirnov walk, Green/Amber/Red zones.
  4. Module 4 (MAR32.16-40 / MAR32.9): VaR/ES backtesting, NEON breach/ratio scan,
     Basel traffic-light multiplier, Kupiec POF, Christoffersen IND/CC, Acerbi-Szekely Z1/Z2.
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_check_alias_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

# Stack frame offsets inside _main (SP-relative, 208-byte frame; start at +16)
STK_IN_DEV = 16
STK_IN_INO = 24
STK_OUT_PATH = 32
STK_OUT_BYTES = 40
STK_N_CR = 48
STK_N_EQ = 56
STK_N_OTH = 64
STK_NMRF_M = 72
STK_ES_ALPHA = 80
STK_VAR_ALPHA = 88
STK_Q_ES = 96
STK_P_VAR = 104
STK_PTR_ES = 112
STK_PTR_PH = 120
STK_PTR_PR = 128
STK_PTR_RH = 136
STK_PTR_RR = 144
STK_PTR_NMRF = 152
STK_T_START = 160
STK_PER_DESK = 168
STK_N_NMRF = 176
STK_IN_SIZE = 184
STK_SCRATCH0 = 192
STK_SCRATCH1 = 200


def _add_rodata_constants(asm: Arm64Asm) -> None:
    """Emit all immutable FP64/NEON/lookup constants into __const."""
    # Core scalars
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_neg_one", -1.0)
    asm.add_f64_const("c_two", 2.0)
    asm.add_f64_const("c_neg_two", -2.0)
    asm.add_f64_const("c_six", 6.0)
    asm.add_f64_const("c_ten", 10.0)
    asm.add_f64_const("c_twenty", 20.0)
    asm.add_f64_const("c_036", 0.36)
    asm.add_f64_const("c_064", 0.64)
    # PLAT traffic-light thresholds (BCBS MAR32.40)
    asm.add_f64_const("c_pla_sp_red", 0.70)
    asm.add_f64_const("c_pla_sp_grn", 0.80)
    asm.add_f64_const("c_pla_ks_grn", 0.09)
    asm.add_f64_const("c_pla_ks_red", 0.12)
    # Quiet NaN & +Inf
    asm.add_u64_const("c_qnan", 0x7FF8000000000000)
    asm.add_u64_const("c_pos_inf", 0x7FF0000000000000)
    # NEON 2-wide constants
    asm.add_f64x2_const("c_two_2d", 2.0, 2.0)
    # _ln_f64 constants (Cody-Waite split of ln(2) + odd reciprocal Taylor series)
    asm.add_f64_const("c_sqrt2", 1.4142135623730951)
    asm.add_u64_const("c_ln2_hi", 0x3FE62E42FEE00000)
    asm.add_u64_const("c_ln2_lo", 0x3DEA39EF35793C76)
    for k in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        asm.add_f64_const(f"c_inv{k}", 1.0 / float(k))
    # BCBS MAR32.9 Table 1 multiplier table for 0..10+ exceptions
    mults = [1.50, 1.50, 1.50, 1.50, 1.50, 1.70, 1.76, 1.83, 1.88, 1.92, 2.00]
    asm.add_rodata("c_mar33_mult", b"".join(struct.pack("<d", v) for v in mults), align=8)


def _emit_ln_f64(asm: Arm64Asm) -> None:
    """Leaf subroutine `_ln_f64`: D0 = ln(D0) for D0 > 0 (zero libm).

    Clobbers: x9, x10, x11, d1..d7. Preserves all callee-saved regs and x0..x8.
    """
    asm.label("_ln_f64")
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.sub_imm(10, 10, 1023)  # x10 = signed exponent
    asm.ubfx(11, 9, 0, 52)
    asm.movz(9, 0x3FF0, 48)
    asm.orr_reg(11, 11, 9)
    asm.fmov_d_x(1, 11)  # d1 = m in [1.0, 2.0)

    asm.ldr_d_lit(2, "c_sqrt2")
    asm.fcmp_d(1, 2)
    asm.b_cond("ls", "_ln_no_scale")
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(1, 1, 2)
    asm.add_imm(10, 10, 1)
    asm.label("_ln_no_scale")

    # u = (m - 1) / (m + 1), s = u * u
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(3, 1, 2)  # m - 1
    asm.fadd_d(4, 1, 2)  # m + 1
    asm.fdiv_d(4, 3, 4)  # d4 = u
    asm.fmul_d(5, 4, 4)  # d5 = s = u^2

    # Horner evaluation of P(s) = 1/3 + s*(1/5 + ... + s*(1/19))
    asm.ldr_d_lit(6, "c_inv19")
    for k in (17, 15, 13, 11, 9, 7, 5, 3):
        asm.ldr_d_lit(7, f"c_inv{k}")
        asm.fmadd_d(6, 6, 5, 7)

    # ln(m) = 2*u + (2*u)*(s*P(s))
    asm.ldr_d_lit(7, "c_two")
    asm.fmul_d(4, 4, 7)  # d4 = 2*u
    asm.fmul_d(5, 5, 6)  # d5 = s * P(s)
    asm.fmadd_d(2, 4, 5, 4)  # d2 = ln(m)

    # Cody-Waite: (exp * ln2_lo + ln(m)) + exp * ln2_hi
    asm.scvtf_d_x(3, 10)
    asm.ldr_d_lit(6, "c_ln2_lo")
    asm.fmadd_d(2, 3, 6, 2)
    asm.ldr_d_lit(7, "c_ln2_hi")
    asm.fmadd_d(0, 3, 7, 2)
    asm.ret()


def _emit_xlogx_ratio(asm: Arm64Asm) -> None:
    """Subroutine `_xlogx_ratio`: x0 = k (u64), x1 = n (u64) -> d0 = k * ln(k/n) if k>0 else 0.0."""
    asm.label("_xlogx_ratio")
    asm.stp_pre(FP, LR, SP, -32)
    asm.cbz(0, "_xlogx_zero")
    asm.cbz(1, "_xlogx_zero")
    asm.ucvtf_d_x(1, 0)  # d1 = k
    asm.ucvtf_d_x(2, 1)  # d2 = n
    asm.str_d(1, SP, 16)
    asm.fdiv_d(0, 1, 2)  # d0 = k / n
    asm.bl("_ln_f64")
    asm.ldr_d(1, SP, 16)
    asm.fmul_d(0, 1, 0)
    asm.ldp_post(FP, LR, SP, 32)
    asm.ret()

    asm.label("_xlogx_zero")
    asm.movi_2d_zero(0)
    asm.ldp_post(FP, LR, SP, 32)
    asm.ret()


def _emit_es_one_bucket(asm: Arm64Asm) -> None:
    """Leaf subroutine `_es_one_bucket`: NEON Top-K threshold filter (k<=31) or QuickSelect + NEON tail sum.

    Input:  x0 = src_pnl_ptr, x1 = n (>= 1), x2 = scratch_ptr (16B aligned), d0 = q = 1 - alpha
    Output: d0 = max(0.0, ES_alpha)
    Clobbers: x3..x15, v1..v7.
    """
    asm.label("_es_one_bucket")
    # m = q * n, k = floor(m)
    asm.ucvtf_d_x(1, 1)  # d1 = (double)n
    asm.fmul_d(2, 0, 1)  # d2 = m
    asm.fcvtms_x_d(6, 2)  # x6 = k = floor(m)
    asm.cmp(6, 1)
    asm.b_cond("lo", "_es_k_ok")
    asm.sub_imm(6, 1, 1)
    asm.label("_es_k_ok")

    # Fast path 1: k == 0 -> NEON/scalar max over -src_pnl[0..n-1]
    asm.cbnz(6, "_es_check_topk")
    asm.ldr_d(0, 0, 0)
    asm.fneg_d(0, 0)
    asm.movz(3, 1)
    asm.label("_es_max_loop")
    asm.cmp(3, 1)
    asm.b_cond("hs", "_es_floor_ret")
    asm.ldr_d_reg_lsl3(1, 0, 3)
    asm.fneg_d(1, 1)
    asm.fmax_d(0, 0, 1)
    asm.add_imm(3, 3, 1)
    asm.b("_es_max_loop")

    # Fast path 2a: k == 6 (Basel III standard W=250, alpha=0.975 -> top 7 worst P&Ls)
    # 100% register-resident in d20..d26 (zero scratch memory, branchless 12-instr sorting network!)
    asm.label("_es_check_topk")
    asm.cmp_imm(6, 6)
    asm.b_cond("ne", "_es_check_topk31")

    asm.label("_scan_seven")
    asm.mov(14, LR)  # save return address in scratch x14 (leaf-compatible)
    asm.ldr_d_lit(20, "c_pos_inf")
    asm.fmov_d(21, 20)
    asm.fmov_d(22, 20)
    asm.fmov_d(23, 20)
    asm.fmov_d(24, 20)
    asm.fmov_d(25, 20)
    asm.fmov_d(26, 20)

    # Seed d20..d26 from first 7 P&Ls via branchless register network
    asm.mov(4, 0)  # src cursor
    asm.movz(8, 7)
    asm.label("_es_r7_seed")
    asm.ldr_d_post(3, 4, 8)
    asm.bl("_ins_reg7")
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_es_r7_seed")

    # Stream remaining n - 7 elements 4-wide using 256-bit ldp_q + dual parallel fminp
    asm.sub_imm(8, 1, 7)
    asm.lsr_imm(3, 8, 2)  # quads = (n - 7) // 4
    asm.cbz(3, "_es_r7_rem")

    asm.label("_es_r7_loop")
    asm.ldp_q_post(16, 17, 4, 32)
    asm.fminp_d(5, 16)
    asm.fminp_d(6, 17)
    asm.fcmp_d(5, 26)
    asm.b_cond("mi", "_es_r7_hit0")
    asm.label("_es_r7_chk1")
    asm.fcmp_d(6, 26)
    asm.b_cond("mi", "_es_r7_hit1")
    asm.label("_es_r7_next")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_es_r7_loop")
    asm.b("_es_r7_rem")

    asm.label("_es_r7_hit0")
    asm.fcmp_d(16, 26)
    asm.b_cond("pl", "_es_r7_h0_l1")
    asm.fmov_d(3, 16)
    asm.bl("_ins_reg7")
    asm.label("_es_r7_h0_l1")
    asm.dup_d_elem1(3, 16)
    asm.fcmp_d(3, 26)
    asm.b_cond("pl", "_es_r7_chk1")
    asm.bl("_ins_reg7")
    asm.b("_es_r7_chk1")

    asm.label("_es_r7_hit1")
    asm.fcmp_d(17, 26)
    asm.b_cond("pl", "_es_r7_h1_l1")
    asm.fmov_d(3, 17)
    asm.bl("_ins_reg7")
    asm.label("_es_r7_h1_l1")
    asm.dup_d_elem1(3, 17)
    asm.fcmp_d(3, 26)
    asm.b_cond("pl", "_es_r7_next")
    asm.bl("_ins_reg7")
    asm.b("_es_r7_next")

    asm.label("_es_r7_rem")
    asm.movz(3, 3)
    asm.and_reg(8, 8, 3)
    asm.cbz(8, "_es_r7_fin")
    asm.label("_es_r7_rem_loop")
    asm.ldr_d_post(3, 4, 8)
    asm.fcmp_d(3, 26)
    asm.b_cond("pl", "_es_r7_rem_next")
    asm.bl("_ins_reg7")
    asm.label("_es_r7_rem_next")
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_es_r7_rem_loop")

    asm.label("_es_r7_fin")
    # Exact descending loss sum: -(d20 + d21 + d22 + d23 + d24 + d25 + (m - 6) * d26) / m
    asm.fadd_d(4, 20, 21)
    asm.fadd_d(4, 4, 22)
    asm.fadd_d(4, 4, 23)
    asm.fadd_d(4, 4, 24)
    asm.fadd_d(4, 4, 25)
    asm.ldr_d_lit(5, "c_six")
    asm.fsub_d(5, 2, 5)  # w = m - 6
    asm.fmadd_d(4, 5, 26, 4)
    asm.fneg_d(4, 4)
    asm.fdiv_d(0, 4, 2)
    asm.movi_2d_zero(7)
    asm.fmax_d(0, 0, 7)
    asm.ret(14)

    # Branchless 12-instruction compare-exchange insertion of d3 into sorted d20 <= .. <= d26
    asm.label("_ins_reg7")
    asm.fmax_d(26, 25, 3)
    asm.fmin_d(3, 25, 3)
    asm.fmax_d(25, 24, 3)
    asm.fmin_d(3, 24, 3)
    asm.fmax_d(24, 23, 3)
    asm.fmin_d(3, 23, 3)
    asm.fmax_d(23, 22, 3)
    asm.fmin_d(3, 22, 3)
    asm.fmax_d(22, 21, 3)
    asm.fmin_d(3, 21, 3)
    asm.fmax_d(21, 20, 3)
    asm.fmin_d(20, 20, 3)
    asm.ret()

    # Fast path 2b: general 1 <= k <= 31 (K = k + 1 <= 32, covers W <= 1280 at 97.5% ES!)
    # Streaming NEON 2-wide threshold filter: maintains sorted descending top-K in scratch[0..k]
    asm.label("_es_check_topk31")
    asm.cmp_imm(6, 31)
    asm.b_cond("hi", "_es_general_copy")

    # Seed scratch[0..k] with first K = k + 1 negated elements, insertion-sorted descending
    asm.add_imm(7, 6, 1)  # x7 = K = k + 1
    asm.ldr_d(3, 0, 0)
    asm.fneg_d(3, 3)
    asm.str_d(3, 2, 0)
    asm.movz(8, 1)  # idx = 1
    asm.label("_es_seed_loop")
    asm.cmp(8, 7)
    asm.b_cond("hs", "_es_seed_done")
    asm.ldr_d_reg_lsl3(3, 0, 8)
    asm.fneg_d(3, 3)
    asm.mov(9, 8)  # pos = idx
    asm.label("_es_seed_ins")
    asm.cbz(9, "_es_seed_place")
    asm.sub_imm(10, 9, 1)
    asm.ldr_d_reg_lsl3(4, 2, 10)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_seed_place")
    asm.str_d_reg_lsl3(4, 2, 9)
    asm.mov(9, 10)
    asm.b("_es_seed_ins")
    asm.label("_es_seed_place")
    asm.str_d_reg_lsl3(3, 2, 9)
    asm.add_imm(8, 8, 1)
    asm.b("_es_seed_loop")

    asm.label("_es_seed_done")
    # d7 = -scratch[k] (negative threshold so pnl < d7  <=>  -pnl > scratch[k])
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)
    # Streaming NEON cursor: x4 = src_pnl + K*8, x8 = remaining = n - K
    asm.add(4, 0, 7, shift_lsl=3)
    asm.sub(8, 1, 7)

    # 4-wide (2x NEON pair) FMINP streaming filter:
    # 9 instructions per 4 FP64 (1x 256-bit ldp, 2x parallel fminp, 0 fneg, 0 umov, 0 reloads!)
    asm.lsr_imm(3, 8, 2)  # quads = remaining // 4
    asm.cbz(3, "_es_tk_rem_chk")

    asm.label("_es_tk4_loop")
    asm.ldp_q_post(16, 17, 4, 32)  # v16 = pnl[0..1], v17 = pnl[2..3]
    asm.fminp_d(5, 16)             # d5 = min(pnl[0], pnl[1])
    asm.fminp_d(6, 17)             # d6 = min(pnl[2], pnl[3])
    asm.fcmp_d(5, 7)
    asm.b_cond("mi", "_es_tk4_hit0")
    asm.label("_es_tk4_chk1")
    asm.fcmp_d(6, 7)
    asm.b_cond("mi", "_es_tk4_hit1")
    asm.label("_es_tk4_next")
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_es_tk4_loop")
    asm.b("_es_tk_rem_chk")

    # Out-of-line slow path for pair 0 (v16 already in register!)
    asm.label("_es_tk4_hit0")
    asm.fcmp_d(16, 7)              # lane 0 < -thresh?
    asm.b_cond("pl", "_es_tk4_h0_l1")
    asm.fneg_d(3, 16)
    asm.mov(12, 6)
    asm.label("_es_tk4_i00")
    asm.cbz(12, "_es_tk4_p00")
    asm.sub_imm(13, 12, 1)
    asm.ldr_d_reg_lsl3(4, 2, 13)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_tk4_p00")
    asm.str_d_reg_lsl3(4, 2, 12)
    asm.mov(12, 13)
    asm.b("_es_tk4_i00")
    asm.label("_es_tk4_p00")
    asm.str_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)

    asm.label("_es_tk4_h0_l1")
    asm.dup_d_elem1(3, 16)
    asm.fcmp_d(3, 7)
    asm.b_cond("pl", "_es_tk4_chk1")
    asm.fneg_d(3, 3)
    asm.mov(12, 6)
    asm.label("_es_tk4_i01")
    asm.cbz(12, "_es_tk4_p01")
    asm.sub_imm(13, 12, 1)
    asm.ldr_d_reg_lsl3(4, 2, 13)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_tk4_p01")
    asm.str_d_reg_lsl3(4, 2, 12)
    asm.mov(12, 13)
    asm.b("_es_tk4_i01")
    asm.label("_es_tk4_p01")
    asm.str_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)
    asm.b("_es_tk4_chk1")

    # Out-of-line slow path for pair 1 (v17 already in register!)
    asm.label("_es_tk4_hit1")
    asm.fcmp_d(17, 7)              # lane 0 < -thresh?
    asm.b_cond("pl", "_es_tk4_h1_l1")
    asm.fneg_d(3, 17)
    asm.mov(12, 6)
    asm.label("_es_tk4_i10")
    asm.cbz(12, "_es_tk4_p10")
    asm.sub_imm(13, 12, 1)
    asm.ldr_d_reg_lsl3(4, 2, 13)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_tk4_p10")
    asm.str_d_reg_lsl3(4, 2, 12)
    asm.mov(12, 13)
    asm.b("_es_tk4_i10")
    asm.label("_es_tk4_p10")
    asm.str_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)

    asm.label("_es_tk4_h1_l1")
    asm.dup_d_elem1(3, 17)
    asm.fcmp_d(3, 7)
    asm.b_cond("pl", "_es_tk4_next")
    asm.fneg_d(3, 3)
    asm.mov(12, 6)
    asm.label("_es_tk4_i11")
    asm.cbz(12, "_es_tk4_p11")
    asm.sub_imm(13, 12, 1)
    asm.ldr_d_reg_lsl3(4, 2, 13)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_tk4_p11")
    asm.str_d_reg_lsl3(4, 2, 12)
    asm.mov(12, 13)
    asm.b("_es_tk4_i11")
    asm.label("_es_tk4_p11")
    asm.str_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)
    asm.b("_es_tk4_next")

    # Remainder (0..3 elements) scalar cleanup
    asm.label("_es_tk_rem_chk")
    asm.movz(3, 3)
    asm.and_reg(8, 8, 3)  # rem = remaining & 3
    asm.cbz(8, "_es_qs_done")

    asm.label("_es_tk_rem_loop")
    asm.ldr_d_post(3, 4, 8)
    asm.fcmp_d(3, 7)
    asm.b_cond("pl", "_es_tk_rem_next")
    asm.fneg_d(3, 3)
    asm.mov(12, 6)
    asm.label("_es_tk_inso")
    asm.cbz(12, "_es_tk_po")
    asm.sub_imm(13, 12, 1)
    asm.ldr_d_reg_lsl3(4, 2, 13)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_tk_po")
    asm.str_d_reg_lsl3(4, 2, 12)
    asm.mov(12, 13)
    asm.b("_es_tk_inso")
    asm.label("_es_tk_po")
    asm.str_d_reg_lsl3(3, 2, 12)
    asm.ldr_d_reg_lsl3(7, 2, 6)
    asm.fneg_d(7, 7)
    asm.label("_es_tk_rem_next")
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_es_tk_rem_loop")
    asm.b("_es_qs_done")

    # General path (k >= 32): NEON 2-wide negation copy + iterative Hoare QuickSelect
    asm.label("_es_general_copy")
    asm.mov(4, 0)
    asm.mov(5, 2)
    asm.lsr_imm(3, 1, 1)
    asm.cbz(3, "_es_neg_tail")
    asm.label("_es_neg_loop")
    asm.ldr_q_post(1, 4, 16)
    asm.fneg_2d(1, 1)
    asm.str_q_post(1, 5, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_es_neg_loop")

    asm.label("_es_neg_tail")
    asm.movz(3, 1)
    asm.and_reg(3, 1, 3)
    asm.cbz(3, "_es_quickselect")
    asm.ldr_d(1, 4, 0)
    asm.fneg_d(1, 1)
    asm.str_d(1, 5, 0)

    # 2. Iterative Hoare QuickSelect (descending) for index k = x6
    asm.label("_es_quickselect")
    asm.movz(7, 0)  # lo = 0
    asm.sub_imm(8, 1, 1)  # hi = n - 1

    asm.label("_es_qs_outer")
    asm.cmp(7, 8)
    asm.b_cond("hs", "_es_qs_sort_k")

    # mid = (lo + hi) >> 1; branchless median-of-3(a[lo], a[mid], a[hi]) -> d3
    asm.add(9, 7, 8)
    asm.lsr_imm(9, 9, 1)
    asm.ldr_d_reg_lsl3(3, 2, 7)  # a[lo]
    asm.ldr_d_reg_lsl3(4, 2, 9)  # a[mid]
    asm.ldr_d_reg_lsl3(5, 2, 8)  # a[hi]
    asm.fmin_d(6, 3, 4)
    asm.fmax_d(7, 3, 4)
    asm.fmin_d(7, 7, 5)
    asm.fmax_d(3, 6, 7)  # d3 = pivot

    asm.mov(10, 7)  # i = lo
    asm.mov(11, 8)  # j = hi

    asm.label("_es_qs_part")
    asm.label("_es_qs_i")
    asm.ldr_d_reg_lsl3(4, 2, 10)
    asm.fcmp_d(4, 3)
    asm.b_cond("le", "_es_qs_j")
    asm.add_imm(10, 10, 1)
    asm.b("_es_qs_i")

    asm.label("_es_qs_j")
    asm.ldr_d_reg_lsl3(5, 2, 11)
    asm.fcmp_d(5, 3)
    asm.b_cond("pl", "_es_qs_chk")
    asm.sub_imm(11, 11, 1)
    asm.b("_es_qs_j")

    asm.label("_es_qs_chk")
    asm.cmp(10, 11)
    asm.b_cond("hs", "_es_qs_split")
    asm.str_d_reg_lsl3(5, 2, 10)
    asm.str_d_reg_lsl3(4, 2, 11)
    asm.add_imm(10, 10, 1)
    asm.sub_imm(11, 11, 1)
    asm.cmp(10, 11)
    asm.b_cond("ls", "_es_qs_part")

    asm.label("_es_qs_split")
    asm.cmp(6, 11)
    asm.b_cond("hi", "_es_qs_right")
    asm.mov(8, 11)
    asm.b("_es_qs_outer")
    asm.label("_es_qs_right")
    asm.add_imm(7, 11, 1)
    asm.b("_es_qs_outer")

    # Sort top-k slice scratch[0..k-1] descending so summation order is 0-ULP deterministic
    asm.label("_es_qs_sort_k")
    asm.movz(8, 1)  # idx = 1
    asm.label("_es_qsk_loop")
    asm.cmp(8, 6)
    asm.b_cond("hs", "_es_qs_done")
    asm.ldr_d_reg_lsl3(3, 2, 8)
    asm.mov(9, 8)
    asm.label("_es_qsk_ins")
    asm.cbz(9, "_es_qsk_place")
    asm.sub_imm(10, 9, 1)
    asm.ldr_d_reg_lsl3(4, 2, 10)
    asm.fcmp_d(3, 4)
    asm.b_cond("le", "_es_qsk_place")
    asm.str_d_reg_lsl3(4, 2, 9)
    asm.mov(9, 10)
    asm.b("_es_qsk_ins")
    asm.label("_es_qsk_place")
    asm.str_d_reg_lsl3(3, 2, 9)
    asm.add_imm(8, 8, 1)
    asm.b("_es_qsk_loop")

    # 3. NEON 2-wide FP64 sum over scratch[0 .. k-1]
    asm.label("_es_qs_done")
    asm.movi_2d_zero(4)  # v4 = [0.0, 0.0]
    asm.mov(5, 2)  # cursor
    asm.lsr_imm(3, 6, 1)  # k // 2
    asm.cbz(3, "_es_sum_tail")
    asm.label("_es_sum_loop")
    asm.ldr_q_post(5, 5, 16)
    asm.fadd_2d(4, 4, 5)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_es_sum_loop")

    asm.label("_es_sum_tail")
    asm.faddp_d(4, 4)
    asm.movz(3, 1)
    asm.and_reg(3, 6, 3)
    asm.cbz(3, "_es_frac")
    asm.ldr_d(5, 5, 0)
    asm.fadd_d(4, 4, 5)

    # Fractional weight w = m - k, ES = (sum + w * scratch[k]) / m
    asm.label("_es_frac")
    asm.ucvtf_d_x(5, 6)  # (double)k
    asm.fsub_d(5, 2, 5)  # w = m - k
    asm.ldr_d_reg_lsl3(6, 2, 6)  # L_(k)
    asm.fmadd_d(4, 5, 6, 4)
    asm.fdiv_d(0, 4, 2)

    asm.label("_es_floor_ret")
    asm.movi_2d_zero(7)
    asm.fmax_d(0, 0, 7)
    asm.ret()


def _emit_lh_es_5buckets(asm: Arm64Asm) -> None:
    """Subroutine `_lh_es_5buckets`: BCBS MAR33.4 5-horizon liquidity-adjusted ES (NEON cascade).

    Input:  x0 = ptr_5xN, x1 = W, x2 = row_stride_bytes, x3 = scratch_ptr,
            x4 = out_buckets_ptr (or 0), d0 = q_es
    Output: d0 = sqrt(b0^2 + b1^2 + 2*b2^2 + 2*b3^2 + 6*b4^2)
    """
    asm.label("_lh_es_5buckets")
    asm.stp_pre(FP, LR, SP, -112)
    # Save inputs on stack [SP+16..64], local b[0..4] at [SP+64..104]
    asm.stp(0, 1, SP, 16)
    asm.stp(2, 3, SP, 32)
    asm.str(4, SP, 48)
    asm.str_d(0, SP, 56)

    # Loop j = 0..4 (stored at [SP+104] or just unroll 5 clean calls!)
    # Unrolling 5 calls avoids loop bookkeeping and keeps stack tight.
    for j in range(5):
        asm.ldr(0, SP, 16)  # base ptr
        if j > 0:
            asm.ldr(2, SP, 32)  # row_stride_bytes
            if j == 1:
                asm.add(0, 0, 2)
            elif j == 2:
                asm.add(0, 0, 2, shift_lsl=1)
            elif j == 3:
                asm.add(0, 0, 2)
                asm.add(0, 0, 2, shift_lsl=1)
            elif j == 4:
                asm.add(0, 0, 2, shift_lsl=2)
        asm.ldr(1, SP, 24)  # W
        asm.ldr(2, SP, 40)  # scratch_ptr
        asm.ldr_d(0, SP, 56)  # q_es
        asm.bl("_es_one_bucket")
        asm.str_d(0, SP, 64 + j * 8)

    # Optionally write b0..b4 to out_buckets_ptr
    asm.ldr(4, SP, 48)
    asm.cbz(4, "_lh_skip_store")
    asm.ldr_q(1, SP, 64)
    asm.ldr_q(2, SP, 80)
    asm.ldr_d(3, SP, 96)
    asm.str_q(1, 4, 0)
    asm.str_q(2, 4, 16)
    asm.str_d(3, 4, 32)

    asm.label("_lh_skip_store")
    # NEON 2-wide FP64 cascade: b0^2 + b1^2 + 2*(b2^2 + b3^2) + 6*b4^2
    asm.ldr_q(1, SP, 64)  # [b0, b1]
    asm.ldr_q(2, SP, 80)  # [b2, b3]
    asm.ldr_d(3, SP, 96)  # b4
    asm.fmul_2d(1, 1, 1)
    asm.fmul_2d(2, 2, 2)
    asm.ldr_q_lit(4, "c_two_2d")
    asm.fmla_2d(1, 2, 4)
    asm.faddp_d(0, 1)
    asm.fmul_d(3, 3, 3)
    asm.ldr_d_lit(5, "c_six")
    asm.fmadd_d(0, 3, 5, 0)
    asm.fsqrt_d(0, 0)

    asm.ldp_post(FP, LR, SP, 112)
    asm.ret()


def _emit_heapsort_pairs(asm: Arm64Asm) -> None:
    """Leaf subroutine `_heapsort_pairs`: Iterative O(N log N) HeapSort on 16B (f64 val, u64 idx) pairs.

    Input:  x0 = pairs_ptr, x1 = n (>= 2)
    Output: sorted ascending by `val` in-place.
    Clobbers: x2..x12, v0..v3.
    """
    asm.label("_heapsort_pairs")
    # Phase 1: build max-heap, root = (n >> 1) - 1 down to 0
    asm.lsr_imm(2, 1, 1)  # root_plus_1 = n // 2
    asm.cbz(2, "_hs_done")
    asm.mov(3, 1)  # heap_len = n

    asm.label("_hs_build_loop")
    asm.sub_imm(2, 2, 1)  # root = x2
    asm.mov(4, 2)  # cur = root
    asm.ldr_q_reg_lsl4(0, 0, 4)  # v0 = pairs[cur] (d0 = val)

    # Sift-down inline (shared pattern)
    asm.label("_hs_b_sift")
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)  # child = 2*cur + 1
    asm.cmp(5, 3)
    asm.b_cond("hs", "_hs_b_place")
    asm.ldr_q_reg_lsl4(1, 0, 5)  # v1 = pairs[child]
    asm.add_imm(6, 5, 1)  # right = child + 1
    asm.cmp(6, 3)
    asm.b_cond("hs", "_hs_b_cmp")
    asm.ldr_q_reg_lsl4(2, 0, 6)  # v2 = pairs[right]
    asm.fcmp_d(2, 1)
    asm.b_cond("le", "_hs_b_cmp")
    asm.mov(5, 6)
    asm.orr_v16b(1, 2, 2)

    asm.label("_hs_b_cmp")
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_hs_b_place")
    asm.str_q_reg_lsl4(1, 0, 4)
    asm.mov(4, 5)
    asm.b("_hs_b_sift")

    asm.label("_hs_b_place")
    asm.str_q_reg_lsl4(0, 0, 4)
    asm.cbnz(2, "_hs_build_loop")

    # Phase 2: extract max from heap, end = n - 1 down to 1
    asm.sub_imm(3, 1, 1)  # end = n - 1
    asm.label("_hs_ext_loop")
    asm.cbz(3, "_hs_done")
    # Swap pairs[0] and pairs[end], then sift down root=0 with heap_len=end
    asm.ldr_q(1, 0, 0)  # max element
    asm.ldr_q_reg_lsl4(0, 0, 3)  # new root element v0
    asm.str_q_reg_lsl4(1, 0, 3)  # store max at pairs[end]

    asm.movz(4, 0)  # cur = 0
    asm.label("_hs_e_sift")
    asm.lsl_imm(5, 4, 1)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("hs", "_hs_e_place")
    asm.ldr_q_reg_lsl4(1, 0, 5)
    asm.add_imm(6, 5, 1)
    asm.cmp(6, 3)
    asm.b_cond("hs", "_hs_e_cmp")
    asm.ldr_q_reg_lsl4(2, 0, 6)
    asm.fcmp_d(2, 1)
    asm.b_cond("le", "_hs_e_cmp")
    asm.mov(5, 6)
    asm.orr_v16b(1, 2, 2)

    asm.label("_hs_e_cmp")
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_hs_e_place")
    asm.str_q_reg_lsl4(1, 0, 4)
    asm.mov(4, 5)
    asm.b("_hs_e_sift")

    asm.label("_hs_e_place")
    asm.str_q_reg_lsl4(0, 0, 4)
    asm.sub_imm(3, 3, 1)
    asm.b("_hs_ext_loop")

    asm.label("_hs_done")
    asm.ret()


def _emit_assign_midranks(asm: Arm64Asm) -> None:
    """Leaf subroutine `_assign_midranks`: assign exact 1-based tie-averaged midranks.

    Input:  x0 = sorted_pairs_ptr (16B each), x1 = rank_out_ptr (f64[W]), x2 = W
    Clobbers: x3..x8, d0..d3.
    """
    asm.label("_assign_midranks")
    asm.ldr_d_lit(3, "c_half")
    asm.movz(3, 0)  # p = 0

    asm.label("_mr_outer")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_mr_done")
    asm.ldr_q_reg_lsl4(0, 0, 3)  # d0 = pairs[p].val
    asm.add_imm(4, 3, 1)  # q = p + 1

    asm.label("_mr_tie_scan")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_mr_tie_end")
    asm.ldr_q_reg_lsl4(1, 0, 4)  # d1 = pairs[q].val
    asm.fcmp_d(1, 0)
    asm.b_cond("ne", "_mr_tie_end")
    asm.add_imm(4, 4, 1)
    asm.b("_mr_tie_scan")

    asm.label("_mr_tie_end")
    # midrank = 0.5 * (p + q + 1)
    asm.add(5, 3, 4)
    asm.add_imm(5, 5, 1)
    asm.ucvtf_d_x(2, 5)
    asm.fmul_d(2, 2, 3)  # d2 = midrank

    # Scatter midrank to rank_out[pairs[t].orig_idx] for t in p..q-1
    asm.mov(6, 3)
    asm.label("_mr_scatter")
    asm.ldr_q_reg_lsl4(1, 0, 6)
    asm.umov_x_d1(7, 1)  # orig_idx
    asm.str_d_reg_lsl3(2, 1, 7)
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 4)
    asm.b_cond("lo", "_mr_scatter")

    asm.mov(3, 4)
    asm.b("_mr_outer")

    asm.label("_mr_done")
    asm.ret()


def _emit_eval_plat(asm: Arm64Asm) -> None:
    """Subroutine `_eval_plat`: PLAT Spearman (NEON Pearson), 2-Sample KS, and MAR32.40 Zone.

    Input: x0=hpl, x1=rtpl, x2=W, x3=pairs_h, x4=pairs_r, x5=rank_h, x6=rank_r, x7=out_desk_ptr
    """
    asm.label("_eval_plat")
    asm.stp_pre(FP, LR, SP, -80)
    asm.stp(0, 1, SP, 16)
    asm.stp(2, 3, SP, 32)
    asm.stp(4, 5, SP, 48)
    asm.stp(6, 7, SP, 64)

    # 1. Populate pairs_h[i] = (hpl[i], i) and pairs_r[i] = (rtpl[i], i)
    asm.movz(8, 0)
    asm.mov(9, 3)  # pairs_h cursor
    asm.mov(10, 4)  # pairs_r cursor
    asm.label("_pla_fill")
    asm.ldr_d_reg_lsl3(0, 0, 8)
    asm.str_d(0, 9, 0)
    asm.str(8, 9, 8)
    asm.add_imm(9, 9, 16)
    asm.ldr_d_reg_lsl3(1, 1, 8)
    asm.str_d(1, 10, 0)
    asm.str(8, 10, 8)
    asm.add_imm(10, 10, 16)
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 2)
    asm.b_cond("lo", "_pla_fill")

    # 2. Sort both pair arrays ascending
    asm.ldr(0, SP, 40)  # pairs_h
    asm.ldr(1, SP, 32)  # W
    asm.bl("_heapsort_pairs")

    asm.ldr(0, SP, 48)  # pairs_r
    asm.ldr(1, SP, 32)  # W
    asm.bl("_heapsort_pairs")

    # 3. Assign tie-averaged midranks
    asm.ldr(0, SP, 40)  # pairs_h
    asm.ldr(1, SP, 56)  # rank_h
    asm.ldr(2, SP, 32)  # W
    asm.bl("_assign_midranks")

    asm.ldr(0, SP, 48)  # pairs_r
    asm.ldr(1, SP, 64)  # rank_r
    asm.ldr(2, SP, 32)  # W
    asm.bl("_assign_midranks")

    # 4. NEON 2-wide FP64 Pearson correlation on (rank_h, rank_r)
    asm.ldr(2, SP, 32)  # W
    asm.add_imm(8, 2, 1)
    asm.ucvtf_d_x(0, 8)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.dup_2d_elem0(0, 0)  # v0 = [rbar, rbar]

    asm.movi_2d_zero(1)  # v1 = sxy
    asm.movi_2d_zero(2)  # v2 = sxx
    asm.movi_2d_zero(3)  # v3 = syy

    asm.ldr(9, SP, 56)  # rank_h cursor
    asm.ldr(10, SP, 64)  # rank_r cursor
    asm.lsr_imm(8, 2, 1)  # W // 2
    asm.cbz(8, "_pla_pear_tail")

    asm.label("_pla_pear_loop")
    asm.ldr_q_post(4, 9, 16)
    asm.ldr_q_post(5, 10, 16)
    asm.fsub_2d(4, 4, 0)
    asm.fsub_2d(5, 5, 0)
    asm.fmla_2d(1, 4, 5)
    asm.fmla_2d(2, 4, 4)
    asm.fmla_2d(3, 5, 5)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_pla_pear_loop")

    asm.label("_pla_pear_tail")
    asm.faddp_d(1, 1)  # d1 = sxy
    asm.faddp_d(2, 2)  # d2 = sxx
    asm.faddp_d(3, 3)  # d3 = syy
    asm.movz(8, 1)
    asm.and_reg(8, 2, 8)
    asm.cbz(8, "_pla_pear_fin")
    asm.ldr_d(4, 9, 0)
    asm.ldr_d(5, 10, 0)
    asm.fsub_d(4, 4, 0)
    asm.fsub_d(5, 5, 0)
    asm.fmadd_d(1, 4, 5, 1)
    asm.fmadd_d(2, 4, 4, 2)
    asm.fmadd_d(3, 5, 5, 3)

    asm.label("_pla_pear_fin")
    asm.fmul_d(4, 2, 3)  # sxx * syy
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_pla_sp_ok")
    asm.ldr_d_lit(6, "c_qnan")
    asm.b("_pla_ks_start")

    asm.label("_pla_sp_ok")
    asm.fsqrt_d(4, 4)
    asm.fdiv_d(6, 1, 4)  # d6 = spearman
    asm.ldr_d_lit(5, "c_one")
    asm.fmin_d(6, 6, 5)
    asm.ldr_d_lit(5, "c_neg_one")
    asm.fmax_d(6, 6, 5)

    # 5. Exact Two-Pointer 2-Sample KS Walk on sorted pairs_h, pairs_r
    asm.label("_pla_ks_start")
    asm.ldr(3, SP, 40)  # pairs_h
    asm.ldr(4, SP, 48)  # pairs_r
    asm.ldr(2, SP, 32)  # W
    asm.movz(8, 0)  # i = 0
    asm.movz(9, 0)  # j = 0
    asm.movz(10, 0)  # max_diff = 0

    asm.label("_pla_ks_loop")
    asm.cmp(8, 2)
    asm.b_cond("hs", "_pla_ks_done")
    asm.cmp(9, 2)
    asm.b_cond("hs", "_pla_ks_done")

    asm.ldr_q_reg_lsl4(0, 3, 8)  # d0 = vh
    asm.ldr_q_reg_lsl4(1, 4, 9)  # d1 = vr
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_pla_ks_adv_i")  # vh < vr
    asm.b_cond("gt", "_pla_ks_adv_j")  # vh > vr

    # vh == vr (or NaN): advance BOTH past ties
    asm.label("_pla_ks_eq_i")
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 2)
    asm.b_cond("hs", "_pla_ks_eq_j")
    asm.ldr_q_reg_lsl4(2, 3, 8)
    asm.fcmp_d(2, 0)
    asm.b_cond("eq", "_pla_ks_eq_i")

    asm.label("_pla_ks_eq_j")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 2)
    asm.b_cond("hs", "_pla_ks_upd")
    asm.ldr_q_reg_lsl4(2, 4, 9)
    asm.fcmp_d(2, 1)
    asm.b_cond("eq", "_pla_ks_eq_j")
    asm.b("_pla_ks_upd")

    asm.label("_pla_ks_adv_i")
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 2)
    asm.b_cond("hs", "_pla_ks_upd")
    asm.ldr_q_reg_lsl4(2, 3, 8)
    asm.fcmp_d(2, 0)
    asm.b_cond("eq", "_pla_ks_adv_i")
    asm.b("_pla_ks_upd")

    asm.label("_pla_ks_adv_j")
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 2)
    asm.b_cond("hs", "_pla_ks_upd")
    asm.ldr_q_reg_lsl4(2, 4, 9)
    asm.fcmp_d(2, 1)
    asm.b_cond("eq", "_pla_ks_adv_j")

    asm.label("_pla_ks_upd")
    # diff = |i - j|
    asm.subs(11, 8, 9)
    asm.b_cond("ge", "_pla_ks_pos")
    asm.neg(11, 11)
    asm.label("_pla_ks_pos")
    asm.cmp(11, 10)
    asm.csel(10, 11, 10, "hi")
    asm.b("_pla_ks_loop")

    asm.label("_pla_ks_done")
    # d7 = pla_ks = max_diff / W
    asm.ucvtf_d_x(7, 10)
    asm.ucvtf_d_x(2, 2)
    asm.fdiv_d(7, 7, 2)

    # 6. MAR32.40 Traffic-Light Zone: 0=Green, 1=Amber, 2=Red
    asm.movz(11, 2)  # default Red
    asm.fcmp_d(6, 6)  # NaN check on spearman
    asm.b_cond("vs", "_pla_zone_store")
    asm.ldr_d_lit(0, "c_pla_sp_red")
    asm.fcmp_d(6, 0)
    asm.b_cond("mi", "_pla_zone_store")  # spearman < 0.70 -> Red
    asm.ldr_d_lit(0, "c_pla_ks_red")
    asm.fcmp_d(7, 0)
    asm.b_cond("gt", "_pla_zone_store")  # ks > 0.12 -> Red

    # Not Red: check Green (spearman > 0.80 AND ks < 0.09)
    asm.movz(11, 1)  # Amber
    asm.ldr_d_lit(0, "c_pla_sp_grn")
    asm.fcmp_d(6, 0)
    asm.b_cond("le", "_pla_zone_store")
    asm.ldr_d_lit(0, "c_pla_ks_grn")
    asm.fcmp_d(7, 0)
    asm.b_cond("pl", "_pla_zone_store")  # NOT ordered < 0.09 -> Amber
    asm.movz(11, 0)  # Green!

    asm.label("_pla_zone_store")
    asm.ldr(7, SP, 72)  # out_desk_ptr
    asm.str_d(6, 7, 128)  # pla_spearman
    asm.str_d(7, 7, 136)  # pla_ks
    asm.str(11, 7, 144)   # pla_zone
    asm.str(10, 7, 152)   # pla_ks_num

    asm.ldp_post(FP, LR, SP, 80)
    asm.ret()


def _emit_eval_backtest(asm: Arm64Asm) -> None:
    """Subroutine `_eval_backtest`: NEON breach/ratio scan + Kupiec + Christoffersen + Acerbi-Szekely.

    Input: x0=bt_pnl, x1=bt_var, x2=bt_es, x3=W, x4=out_desk_ptr, d0=p_var
    Output: d0 = bt_multiplier (also writes all 10 Module 4 fields to out_desk_ptr + 160..232)
    """
    asm.label("_eval_backtest")
    asm.stp_pre(FP, LR, SP, -128)
    # Local frame:
    # [SP+16] = W, [SP+24] = out_desk_ptr, [SP+32] = p_var
    # [SP+40] = x, [SP+48] = n00, [SP+56] = n01, [SP+64] = n10, [SP+72] = n11
    # [SP+80] = ratio_sum, [SP+88] = kupiec_lr, [SP+96] = c_ind_lr, [SP+104] = l0_acc
    asm.stp(3, 4, SP, 16)
    asm.str_d(0, SP, 32)

    # NEON 2-wide FP64 breach + ratio + Markov transition scan
    asm.movi_2d_zero(0)  # v0 = ratio_acc [2x f64]
    asm.movz(5, 0)   # x (total breaches)
    asm.movz(6, 0)   # n00
    asm.movz(7, 0)   # n01
    asm.movz(8, 0)   # n10
    asm.movz(9, 0)   # n11
    asm.movz(10, 0)  # prev_b
    asm.movz(11, 0)  # t = 0

    # Pair loop: while t + 2 <= W
    asm.label("_bt_pair_loop")
    asm.add_imm(12, 11, 2)
    asm.cmp(12, 3)
    asm.b_cond("hi", "_bt_odd_check")

    asm.ldr_q_post(1, 0, 16)  # bt_pnl[t, t+1]
    asm.fneg_2d(1, 1)         # loss = -pnl
    asm.ldr_q_post(2, 1, 16)  # bt_var[t, t+1]
    asm.ldr_q_post(3, 2, 16)  # bt_es[t, t+1]
    asm.fcmgt_2d(4, 1, 2)     # mask = (loss > var)
    asm.fdiv_2d(5, 1, 3)      # loss / es
    asm.and_v16b(5, 5, 4)     # masked ratio
    asm.fadd_2d(0, 0, 5)      # accumulate

    # Extract lane 0 breach bit -> x13, lane 1 breach bit -> x14
    asm.umov_x_d0(13, 4)
    asm.movz(15, 1)
    asm.and_reg(13, 13, 15)
    asm.umov_x_d1(14, 4)
    asm.and_reg(14, 14, 15)

    asm.add(5, 5, 13)
    asm.add(5, 5, 14)

    # Transition for lane 0 (only if t > 0)
    asm.cbz(11, "_bt_lane0_first")
    # Increment n_{prev_b, b0}
    asm.cbnz(10, "_bt_l0_p1")
    asm.cbnz(13, "_bt_l0_01")
    asm.add_imm(6, 6, 1)
    asm.b("_bt_lane1_tr")
    asm.label("_bt_l0_01")
    asm.add_imm(7, 7, 1)
    asm.b("_bt_lane1_tr")
    asm.label("_bt_l0_p1")
    asm.cbnz(13, "_bt_l0_11")
    asm.add_imm(8, 8, 1)
    asm.b("_bt_lane1_tr")
    asm.label("_bt_l0_11")
    asm.add_imm(9, 9, 1)
    asm.b("_bt_lane1_tr")

    asm.label("_bt_lane0_first")
    # t == 0: no incoming transition, prev becomes b0
    asm.label("_bt_lane1_tr")
    # Transition (b0 -> b1) ALWAYS exists since t+1 >= 1
    asm.cbnz(13, "_bt_l1_p1")
    asm.cbnz(14, "_bt_l1_01")
    asm.add_imm(6, 6, 1)
    asm.b("_bt_pair_next")
    asm.label("_bt_l1_01")
    asm.add_imm(7, 7, 1)
    asm.b("_bt_pair_next")
    asm.label("_bt_l1_p1")
    asm.cbnz(14, "_bt_l1_11")
    asm.add_imm(8, 8, 1)
    asm.b("_bt_pair_next")
    asm.label("_bt_l1_11")
    asm.add_imm(9, 9, 1)

    asm.label("_bt_pair_next")
    asm.mov(10, 14)  # prev_b = b1
    asm.add_imm(11, 11, 2)
    asm.b("_bt_pair_loop")

    # Odd tail element (if W is odd)
    asm.label("_bt_odd_check")
    asm.faddp_d(0, 0)  # d0 = horizontal ratio_sum
    asm.cmp(11, 3)
    asm.b_cond("hs", "_bt_scan_done")
    asm.ldr_d(1, 0, 0)
    asm.fneg_d(1, 1)
    asm.ldr_d(2, 1, 0)
    asm.ldr_d(3, 2, 0)
    asm.movz(13, 0)
    asm.fcmp_d(1, 2)
    asm.b_cond("le", "_bt_odd_tr")
    asm.movz(13, 1)
    asm.fdiv_d(5, 1, 3)
    asm.fadd_d(0, 0, 5)
    asm.add_imm(5, 5, 1)

    asm.label("_bt_odd_tr")
    asm.cbz(11, "_bt_scan_done")
    asm.cbnz(10, "_bt_od_p1")
    asm.cbnz(13, "_bt_od_01")
    asm.add_imm(6, 6, 1)
    asm.b("_bt_scan_done")
    asm.label("_bt_od_01")
    asm.add_imm(7, 7, 1)
    asm.b("_bt_scan_done")
    asm.label("_bt_od_p1")
    asm.cbnz(13, "_bt_od_11")
    asm.add_imm(8, 8, 1)
    asm.b("_bt_scan_done")
    asm.label("_bt_od_11")
    asm.add_imm(9, 9, 1)

    asm.label("_bt_scan_done")
    # Save x, n00, n01, n10, n11, ratio_sum on stack
    asm.stp(5, 6, SP, 40)
    asm.stp(7, 8, SP, 56)
    asm.str(9, SP, 72)
    asm.str_d(0, SP, 80)

    # Basel MAR32.9 zone and multiplier
    asm.movz(12, 2)  # Red
    asm.cmp_imm(5, 9)
    asm.b_cond("hi", "_bt_z_done")
    asm.movz(12, 1)  # Amber
    asm.cmp_imm(5, 4)
    asm.b_cond("hi", "_bt_z_done")
    asm.movz(12, 0)  # Green
    asm.label("_bt_z_done")

    asm.movz(13, 10)
    asm.cmp(5, 13)
    asm.csel(13, 5, 13, "lo")
    asm.adr(14, "c_mar33_mult")
    asm.ldr_d_reg_lsl3(1, 14, 13)  # d1 = bt_mult

    # Store bt_exceptions, bt_zone, bt_mult, packed transitions
    asm.ldr(4, SP, 24)
    asm.str(5, 4, 160)
    asm.str(12, 4, 168)
    asm.str_d(1, 4, 176)
    asm.lsl_imm(13, 6, 32)
    asm.orr_reg(13, 13, 7)
    asm.str(13, 4, 224)  # (n00 << 32) | n01
    asm.lsl_imm(13, 8, 32)
    asm.orr_reg(13, 13, 9)
    asm.str(13, 4, 232)  # (n10 << 32) | n11

    # --- Kupiec (1995) POF Likelihood Ratio ---
    asm.ldr(3, SP, 16)    # W
    asm.ldr(5, SP, 40)    # x
    asm.cbz(5, "_bt_kup_x0")
    asm.cmp(5, 3)
    asm.b_cond("eq", "_bt_kup_xw")

    # General 0 < x < W: 2 * (x * ln(p_hat/p) + (W-x) * ln((1-p_hat)/(1-p)))
    asm.ucvtf_d_x(1, 5)     # x
    asm.ucvtf_d_x(2, 3)     # W
    asm.fdiv_d(3, 1, 2)     # p_hat = x / W
    asm.ldr_d(4, SP, 32)    # p_var
    asm.fdiv_d(0, 3, 4)     # p_hat / p_var
    asm.bl("_ln_f64")
    asm.ldr(5, SP, 40)
    asm.ucvtf_d_x(1, 5)
    asm.fmul_d(0, 1, 0)
    asm.str_d(0, SP, 104)   # term1 = x * ln(p_hat / p_var)

    asm.ldr(3, SP, 16)
    asm.ldr(5, SP, 40)
    asm.sub(6, 3, 5)        # W - x
    asm.ucvtf_d_x(1, 6)
    asm.ucvtf_d_x(2, 3)
    asm.fdiv_d(3, 1, 2)     # 1 - p_hat = (W - x) / W
    asm.ldr_d_lit(4, "c_one")
    asm.ldr_d(5, SP, 32)    # p_var
    asm.fsub_d(4, 4, 5)     # 1 - p_var
    asm.fdiv_d(0, 3, 4)
    asm.bl("_ln_f64")
    asm.ldr(3, SP, 16)
    asm.ldr(5, SP, 40)
    asm.sub(6, 3, 5)
    asm.ucvtf_d_x(1, 6)
    asm.ldr_d(2, SP, 104)
    asm.fmadd_d(0, 1, 0, 2)
    asm.ldr_d_lit(2, "c_two")
    asm.fmul_d(0, 0, 2)
    asm.b("_bt_kup_store")

    asm.label("_bt_kup_x0")
    # -2 * W * ln(1 - p_var)
    asm.ldr_d_lit(1, "c_one")
    asm.ldr_d(2, SP, 32)
    asm.fsub_d(0, 1, 2)
    asm.bl("_ln_f64")
    asm.ldr(3, SP, 16)
    asm.ucvtf_d_x(1, 3)
    asm.ldr_d_lit(2, "c_neg_two")
    asm.fmul_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    asm.b("_bt_kup_store")

    asm.label("_bt_kup_xw")
    # -2 * W * ln(p_var)
    asm.ldr_d(0, SP, 32)
    asm.bl("_ln_f64")
    asm.ldr(3, SP, 16)
    asm.ucvtf_d_x(1, 3)
    asm.ldr_d_lit(2, "c_neg_two")
    asm.fmul_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)

    asm.label("_bt_kup_store")
    asm.movi_2d_zero(7)
    asm.fmax_d(0, 0, 7)
    asm.str_d(0, SP, 88)  # kupiec_lr

    # --- Christoffersen (1998) Independence LR ---
    # l0 = xlogx(n00+n10, W-1) + xlogx(n01+n11, W-1)
    asm.ldr(6, SP, 48)  # n00
    asm.ldr(8, SP, 64)  # n10
    asm.add(0, 6, 8)
    asm.ldr(1, SP, 16)
    asm.sub_imm(1, 1, 1)  # W - 1
    asm.bl("_xlogx_ratio")
    asm.str_d(0, SP, 104)

    asm.ldr(7, SP, 56)  # n01
    asm.ldr(9, SP, 72)  # n11
    asm.add(0, 7, 9)
    asm.ldr(1, SP, 16)
    asm.sub_imm(1, 1, 1)
    asm.bl("_xlogx_ratio")
    asm.ldr_d(1, SP, 104)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, SP, 104)  # l0

    # l1 = xlogx(n00, n00+n01) + xlogx(n01, n00+n01) + xlogx(n10, n10+n11) + xlogx(n11, n10+n11)
    asm.ldr(0, SP, 48)
    asm.ldr(7, SP, 56)
    asm.add(1, 0, 7)
    asm.bl("_xlogx_ratio")
    asm.str_d(0, SP, 96)  # l1_acc

    asm.ldr(0, SP, 56)
    asm.ldr(6, SP, 48)
    asm.add(1, 6, 0)
    asm.bl("_xlogx_ratio")
    asm.ldr_d(1, SP, 96)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, SP, 96)

    asm.ldr(0, SP, 64)
    asm.ldr(9, SP, 72)
    asm.add(1, 0, 9)
    asm.bl("_xlogx_ratio")
    asm.ldr_d(1, SP, 96)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, SP, 96)

    asm.ldr(0, SP, 72)
    asm.ldr(8, SP, 64)
    asm.add(1, 8, 0)
    asm.bl("_xlogx_ratio")
    asm.ldr_d(1, SP, 96)
    asm.fadd_d(0, 0, 1)  # d0 = l1

    asm.ldr_d(1, SP, 104)  # l0
    asm.fsub_d(0, 0, 1)    # l1 - l0
    asm.ldr_d_lit(2, "c_two")
    asm.fmul_d(0, 0, 2)
    asm.movi_2d_zero(7)
    asm.fmax_d(0, 0, 7)    # d0 = c_ind_lr

    asm.ldr_d(1, SP, 88)   # kupiec_lr
    asm.fadd_d(2, 1, 0)    # c_cc_lr = kupiec + c_ind

    asm.ldr(4, SP, 24)
    asm.str_d(1, 4, 184)   # kupiec_lr
    asm.str_d(0, 4, 192)   # christoffersen_ind_lr
    asm.str_d(2, 4, 200)   # christoffersen_cc_lr

    # --- Acerbi-Szekely (2014) Z1 & Z2 ---
    asm.ldr_d(0, SP, 80)   # ratio_sum
    asm.ldr(5, SP, 40)     # x
    asm.ldr_d_lit(3, "c_one")
    asm.cbz(5, "_bt_z1_nan")
    asm.ucvtf_d_x(1, 5)
    asm.fdiv_d(1, 0, 1)
    asm.fsub_d(1, 3, 1)    # z1 = 1 - ratio_sum / x
    asm.b("_bt_z2")
    asm.label("_bt_z1_nan")
    asm.ldr_d_lit(1, "c_qnan")

    asm.label("_bt_z2")
    asm.ldr(3, SP, 16)     # W
    asm.ucvtf_d_x(2, 3)
    asm.ldr_d(4, SP, 32)   # p_var
    asm.fmul_d(2, 2, 4)    # W * p_var
    asm.fdiv_d(2, 0, 2)
    asm.fsub_d(2, 3, 2)    # z2 = 1 - ratio_sum / (W * p_var)

    asm.ldr(4, SP, 24)
    asm.str_d(1, 4, 208)   # acerbi_z1
    asm.str_d(2, 4, 216)   # acerbi_z2

    # Return bt_multiplier in d0
    asm.ldr_d(0, 4, 176)
    asm.ldp_post(FP, LR, SP, 128)
    asm.ret()


def _emit_neon_sum_sq(asm: Arm64Asm) -> None:
    """Leaf helper `_neon_sum_sq`: x0 = ptr (f64[n]), x1 = n -> d0 = sum(x), d1 = sum(x^2)."""
    asm.label("_neon_sum_sq")
    asm.movi_2d_zero(0)  # s1
    asm.movi_2d_zero(1)  # s2
    asm.lsr_imm(2, 1, 1)
    asm.cbz(2, "_nss_tail")
    asm.label("_nss_loop")
    asm.ldr_q_post(2, 0, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fmla_2d(1, 2, 2)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_nss_loop")

    asm.label("_nss_tail")
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 1)
    asm.movz(2, 1)
    asm.and_reg(2, 1, 2)
    asm.cbz(2, "_nss_done")
    asm.ldr_d(2, 0, 0)
    asm.fadd_d(0, 0, 2)
    asm.fmadd_d(1, 2, 2, 1)
    asm.label("_nss_done")
    asm.ret()


def _emit_daily_stress(asm: Arm64Asm) -> None:
    """Stride one with six full tail observations. Keep cutoffs and ES in registers."""
    asm.cmp_imm(25, 1)
    asm.b_cond("ne", "_stress_generic")
    asm.ucvtf_d_x(2, 23)
    asm.ldr_d(0, SP, STK_Q_ES)
    asm.fmul_d(2, 2, 0)  # tail mass, preserved by _scan_seven
    asm.fcvtms_x_d(6, 2)
    asm.cmp_imm(6, 6)
    asm.b_cond("ne", "_stress_generic")
    asm.mov(1, 23)
    asm.sub(13, 24, 23)  # last valid start
    asm.movz(16, 0)
    asm.ldr_d_lit(14, "c_neg_one")
    asm.label("_daily_window")
    asm.add(17, 26, 16, shift_lsl=3)
    for j in range(5):
        # Removing a value equal to the seventh order statistic can change ES.
        # Identical entering and leaving values preserve the whole multiset.
        scan, keep = f"_scan_{j}", f"_keep_{j}"
        asm.cbz(16, scan)
        asm.sub_imm(0, 17, 8)
        asm.ldr_d(3, 0, 0)
        asm.ldr_d_reg_lsl3(4, 0, 23)
        asm.fmin_d(5, 3, 4)
        asm.fcmp_d(5, 8 + j)
        asm.b_cond("gt", keep)
        asm.fcmp_d(3, 4)
        asm.b_cond("eq", keep)
        asm.label(scan)
        asm.mov(0, 17)
        asm.bl("_scan_seven")
        asm.fmov_d(8 + j, 26)
        asm.fmov_d(27 + j, 0)
        asm.label(keep)
        if j < 4:
            asm.add(17, 17, 24, shift_lsl=3)

    asm.zip1_2d(0, 27, 28)
    asm.zip1_2d(1, 29, 30)
    asm.fmul_2d(0, 0, 0)
    asm.fmul_2d(1, 1, 1)
    asm.ldr_q_lit(4, "c_two_2d")
    asm.fmla_2d(0, 1, 4)
    asm.faddp_d(0, 0)
    asm.fmul_d(3, 31, 31)
    asm.ldr_d_lit(5, "c_six")
    asm.fmadd_d(0, 3, 5, 0)
    asm.fsqrt_d(0, 0)
    asm.fcmp_d(0, 14)
    asm.b_cond("le", "_daily_next")
    asm.fmov_d(14, 0)
    asm.str(16, 27, 40)
    asm.label("_daily_next")
    asm.add_imm(16, 16, 1)
    asm.cmp(16, 13)
    asm.b_cond("ls", "_daily_window")
    asm.str_d(14, SP, STK_SCRATCH1)
    asm.b("_stress_win_done")


def build_frtbima_binary(out_path: pathlib.Path) -> dict[str, str | int]:
    """Emit the complete standalone signed Apple Silicon ARM64+NEON Mach-O binary."""
    asm = Arm64Asm()
    _add_rodata_constants(asm)

    # =========================================================================
    # _main(argc=x0, argv=x1)
    # =========================================================================
    asm.label("_main")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 208)

    # Check argc == 3 (prog, in_path, out_path)
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_args_ok")
    emit_exit(asm, 1)
    asm.label("_args_ok")

    asm.ldr(2, 1, 8)   # x2 = in_path
    asm.ldr(3, 1, 16)  # x3 = out_path
    asm.str(3, SP, STK_OUT_PATH)

    # Open, alias-check, and mmap input file RO (min_size = 64)
    asm.mov(0, 2)
    asm.mov(1, 3)
    asm.movz(2, 64)
    asm.add_imm(3, SP, STK_IN_DEV)
    asm.bl("_open_check_mmap_ro")
    asm.mov(19, 0)  # x19 = in_base
    asm.str(1, SP, STK_IN_SIZE)

    # --- Validate 64-byte FIMA v1 Input Header ---
    # magic == b"FRTBIMA1"
    asm.ldr(0, 19, 0)
    magic_u64 = struct.unpack("<Q", b"FRTBIMA1")[0]
    asm.mov_imm64(1, magic_u64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_hdr_magic_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_magic_ok")

    # version == 1, flags == 0
    asm.ldr_w(0, 19, 8)
    asm.cmp_imm(0, 1)
    asm.b_cond("eq", "_hdr_ver_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_ver_ok")
    asm.ldr_w(0, 19, 12)
    asm.cbz(0, "_hdr_flags_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_flags_ok")

    # Load dimensions into callee-saved regs & stack
    asm.ldr_w(22, 19, 16)  # n_desks
    asm.ldr_w(23, 19, 20)  # W
    asm.ldr_w(24, 19, 24)  # H
    asm.ldr_w(25, 19, 28)  # stride
    asm.ldr_w(0, 19, 32)   # n_cr
    asm.ldr_w(1, 19, 36)   # n_eq
    asm.ldr_w(2, 19, 40)   # n_oth
    asm.ldr_w(3, 19, 44)   # M (nmrf_scenarios)
    asm.stp(0, 1, SP, STK_N_CR)
    asm.stp(2, 3, SP, STK_N_OTH)

    # Validate: n_desks >= 1, W >= 2, H >= W, stride >= 1
    asm.cbnz(22, "_hdr_d_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_d_ok")
    asm.cmp_imm(23, 2)
    asm.b_cond("hs", "_hdr_w_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_w_ok")
    asm.cmp(24, 23)
    asm.b_cond("hs", "_hdr_h_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_h_ok")
    asm.cbnz(25, "_hdr_s_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_s_ok")

    # n_nmrf = n_cr + n_eq + n_oth; if n_nmrf > 0 require M >= 1
    asm.add(4, 0, 1)
    asm.add(4, 4, 2)
    asm.str(4, SP, STK_N_NMRF)
    asm.cbz(4, "_hdr_nmrf_ok")
    asm.cbnz(3, "_hdr_nmrf_ok")
    emit_exit(asm, 3)
    asm.label("_hdr_nmrf_ok")

    # Validate 0.0 < es_alpha < 1.0 and 0.0 < var_alpha < 1.0 (reject NaN/Inf/out-of-range)
    asm.ldr_d(0, 19, 48)  # es_alpha
    asm.ldr_d(1, 19, 56)  # var_alpha
    asm.str_d(0, SP, STK_ES_ALPHA)
    asm.str_d(1, SP, STK_VAR_ALPHA)
    asm.ldr_d_lit(2, "c_one")

    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_hdr_ea_lo")
    emit_exit(asm, 3)
    asm.label("_hdr_ea_lo")
    asm.fcmp_d(0, 2)
    asm.b_cond("mi", "_hdr_ea_hi")
    emit_exit(asm, 3)
    asm.label("_hdr_ea_hi")

    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_hdr_va_lo")
    emit_exit(asm, 3)
    asm.label("_hdr_va_lo")
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_hdr_va_hi")
    emit_exit(asm, 3)
    asm.label("_hdr_va_hi")

    # q_es = 1.0 - es_alpha, p_var = 1.0 - var_alpha
    asm.fsub_d(3, 2, 0)
    asm.fsub_d(4, 2, 1)
    for reg in (3, 4):
        asm.fcmp_d(reg, 2)
        asm.b_cond("hs", "_bad_input")
    asm.str_d(3, SP, STK_Q_ES)
    asm.str_d(4, SP, STK_P_VAR)

    # Exact input file size check:
    # per_desk_doubles = 15*W + 5*H + 5 + n_nmrf * (1 + M)
    asm.movz(5, 15)
    asm.mul(5, 5, 23)
    asm.movz(6, 5)
    asm.madd(5, 6, 24, 5)
    asm.add_imm(5, 5, 5)
    asm.add_imm(7, 3, 1)  # 1 + M
    # Bound both products by the mapped payload before multiplying.
    asm.ldr(8, SP, STK_IN_SIZE)
    asm.sub_imm(8, 8, 64)
    asm.lsr_imm(8, 8, 3)
    asm.udiv(8, 8, 22)
    asm.cmp(8, 5)
    asm.b_cond("lo", "_bad_input")
    asm.sub(8, 8, 5)
    asm.udiv(8, 8, 7)
    asm.cmp(8, 4)
    asm.b_cond("lo", "_bad_input")
    asm.madd(5, 4, 7, 5)  # per_desk_doubles
    asm.lsl_imm(5, 5, 3)  # per_desk_bytes
    asm.str(5, SP, STK_PER_DESK)

    asm.mul(6, 5, 22)
    asm.add_imm(6, 6, 64)  # expected file size
    asm.ldr(7, SP, STK_IN_SIZE)
    asm.cmp(7, 6)
    asm.b_cond("eq", "_hdr_size_ok")
    asm.label("_bad_input")
    emit_exit(asm, 3)
    asm.label("_hdr_size_ok")

    # --- Allocate Output Buffer via SYS_mmap ---
    # out_total_bytes = 64 + n_desks * 256
    asm.lsl_imm(0, 22, 8)
    asm.add_imm(0, 0, 64)
    asm.str(0, SP, STK_OUT_BYTES)
    emit_mmap_anon(asm, 0, 20, err_code=6)

    # --- Allocate Scratchpad Buffer via SYS_mmap ---
    # Layout (each 16B aligned):
    #   es_buf:   max(W, M) + 2 doubles
    #   pairs_h:  W * 16 bytes
    #   pairs_r:  W * 16 bytes
    #   rank_h:   W + 2 doubles
    #   rank_r:   W + 2 doubles
    #   nmrf_buf: n_nmrf + 2 doubles
    asm.ldr(0, SP, STK_NMRF_M)
    asm.cmp(23, 0)
    asm.csel(0, 23, 0, "hs")  # max(W, M)
    asm.add_imm(0, 0, 2)
    asm.lsl_imm(0, 0, 3)      # es_buf_bytes
    # Align up to 16B: (x + 15) & ~15 => add 15, lsr 4, lsl 4
    asm.add_imm(0, 0, 15)
    asm.lsr_imm(0, 0, 4)
    asm.lsl_imm(0, 0, 4)

    asm.lsl_imm(1, 23, 4)     # pairs_bytes = W * 16 (already 16B aligned)
    asm.add_imm(2, 23, 2)
    asm.lsl_imm(2, 2, 3)      # rank_bytes
    asm.add_imm(2, 2, 15)
    asm.lsr_imm(2, 2, 4)
    asm.lsl_imm(2, 2, 4)

    asm.ldr(3, SP, STK_N_NMRF)
    asm.add_imm(3, 3, 2)
    asm.lsl_imm(3, 3, 3)      # nmrf_bytes
    asm.add_imm(3, 3, 15)
    asm.lsr_imm(3, 3, 4)
    asm.lsl_imm(3, 3, 4)

    # Total scratch bytes
    asm.add(4, 0, 1)
    asm.add(4, 4, 1)
    asm.add(4, 4, 2)
    asm.add(4, 4, 2)
    asm.add(4, 4, 3)
    asm.add_imm(4, 4, 64)

    # Save relative sizes across mmap syscall using stack slots temporarily
    asm.stp(0, 1, SP, STK_PTR_ES)
    asm.str(2, SP, STK_PTR_RH)
    emit_mmap_anon(asm, 4, 21, err_code=6)

    # Compute exact scratch sub-pointers from x21
    asm.ldp(0, 1, SP, STK_PTR_ES)
    asm.ldr(2, SP, STK_PTR_RH)
    asm.str(21, SP, STK_PTR_ES)
    asm.add(5, 21, 0)
    asm.str(5, SP, STK_PTR_PH)
    asm.add(5, 5, 1)
    asm.str(5, SP, STK_PTR_PR)
    asm.add(5, 5, 1)
    asm.str(5, SP, STK_PTR_RH)
    asm.add(5, 5, 2)
    asm.str(5, SP, STK_PTR_RR)
    asm.add(5, 5, 2)
    asm.str(5, SP, STK_PTR_NMRF)

    # --- Start Apple Silicon High-Resolution Kernel Timer ---
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, SP, STK_T_START)

    # =========================================================================
    # Main Desk Sweep Loop (desk_idx = x28 = 0 .. n_desks - 1)
    # =========================================================================
    asm.add_imm(26, 19, 64)   # cur_in = in_base + 64
    asm.add_imm(27, 20, 64)   # cur_out = out_base + 64
    asm.movz(28, 0)

    asm.label("_desk_loop")
    asm.cmp(28, 22)
    asm.b_cond("hs", "_desks_done")

    # ---- MODULE 1: Multi-Horizon Liquidity-Adjusted ES (MAR33.4-15) ----
    # 1a. Full-set Current ES (also writes buckets b0..b4 to cur_out + 48)
    asm.mov(0, 26)
    asm.mov(1, 23)              # W
    asm.lsl_imm(2, 23, 3)       # row_stride = W * 8
    asm.ldr(3, SP, STK_PTR_ES)
    asm.add_imm(4, 27, 48)      # out_buckets_ptr
    asm.ldr_d(0, SP, STK_Q_ES)
    asm.bl("_lh_es_5buckets")
    asm.str_d(0, 27, 0)         # out.es_fc
    # Advance x26 past full_curr_pnl (5 * W * 8)
    asm.movz(0, 40)
    asm.madd(26, 23, 0, 26)

    # 1b. Reduced-set Current ES
    asm.mov(0, 26)
    asm.mov(1, 23)
    asm.lsl_imm(2, 23, 3)
    asm.ldr(3, SP, STK_PTR_ES)
    asm.movz(4, 0)
    asm.ldr_d(0, SP, STK_Q_ES)
    asm.bl("_lh_es_5buckets")
    asm.str_d(0, 27, 8)         # out.es_rc
    # Advance x26 past red_curr_pnl (5 * W * 8)
    asm.movz(0, 40)
    asm.madd(26, 23, 0, 26)

    # 1c. Rolling Stress-Window Search over red_hist_pnl [5 x H]
    _emit_daily_stress(asm)
    asm.label("_stress_generic")
    # Use stack scratch [SP+STK_SCRATCH0] = s_cur, [SP+STK_SCRATCH1] = best_es_rs (-1.0)
    asm.ldr_d_lit(0, "c_neg_one")
    asm.str_d(0, SP, STK_SCRATCH1)
    asm.movz(0, 0)
    asm.str(0, SP, STK_SCRATCH0)  # s = 0
    asm.str(0, 27, 40)            # best_start_idx = 0

    asm.label("_stress_win_loop")
    asm.ldr(5, SP, STK_SCRATCH0)  # s
    asm.add(6, 5, 23)             # s + W
    asm.cmp(6, 24)                # s + W <= H ?
    asm.b_cond("hi", "_stress_win_done")

    asm.add(0, 26, 5, shift_lsl=3)  # red_hist_pnl + s * 8
    asm.mov(1, 23)                  # W
    asm.lsl_imm(2, 24, 3)           # row_stride = H * 8
    asm.ldr(3, SP, STK_PTR_ES)
    asm.movz(4, 0)
    asm.ldr_d(0, SP, STK_Q_ES)
    asm.bl("_lh_es_5buckets")

    asm.ldr_d(1, SP, STK_SCRATCH1)  # best_es_rs
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_stress_win_next")
    asm.str_d(0, SP, STK_SCRATCH1)
    asm.ldr(5, SP, STK_SCRATCH0)
    asm.str(5, 27, 40)              # out.stress_start_idx = s

    asm.label("_stress_win_next")
    asm.ldr(5, SP, STK_SCRATCH0)
    asm.add(5, 5, 25)               # s += stride
    asm.str(5, SP, STK_SCRATCH0)
    asm.b("_stress_win_loop")

    asm.label("_stress_win_done")
    # Advance x26 past red_hist_pnl (5 * H * 8)
    asm.movz(0, 40)
    asm.madd(26, 24, 0, 26)

    # Compute fc_rc_ratio, es_scaled, and MAR33.15 IMCC
    asm.ldr_d(0, 27, 0)             # es_fc
    asm.ldr_d(1, 27, 8)             # es_rc
    asm.ldr_d(2, SP, STK_SCRATCH1)  # es_rs
    asm.str_d(2, 27, 16)        # out.es_rs
    asm.fcmp_d_zero(1)
    asm.b_cond("gt", "_m1_ratio_ok")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_bad_input")
    asm.fcmp_d_zero(2)
    asm.b_cond("gt", "_bad_input")
    asm.movi_2d_zero(3)
    asm.b("_m1_ratio_done")
    asm.label("_m1_ratio_ok")
    asm.fdiv_d(3, 0, 1)         # ratio = es_fc / es_rc
    asm.ldr_d_lit(5, "c_one")
    asm.fmax_d(3, 3, 5)
    asm.label("_m1_ratio_done")
    asm.str_d(3, 27, 88)        # out.fc_rc_ratio
    asm.fmul_d(4, 2, 3)         # es_scaled = es_rs * ratio
    asm.str_d(4, 27, 24)        # out.es_scaled

    # class_es[5] at x26: sum max(0, class_es[i])
    asm.movi_2d_zero(5)         # class_sum
    asm.movi_2d_zero(7)         # 0.0
    for i in range(5):
        asm.ldr_d(6, 26, i * 8)
        asm.fmax_d(6, 6, 7)
        asm.fadd_d(5, 5, 6)
    asm.add_imm(26, 26, 40)     # advance x26 past class_es[5]

    asm.fcmp_d_zero(5)
    asm.b_cond("le", "_m1_imcc_single")
    # imcc = 0.5 * es_scaled + 0.5 * class_sum
    asm.fadd_d(5, 4, 5)
    asm.ldr_d_lit(6, "c_half")
    asm.fmul_d(4, 5, 6)
    asm.label("_m1_imcc_single")
    asm.str_d(4, 27, 32)        # out.imcc

    # ---- MODULE 2: NMRF Stress Expected Shortfall (MAR33.16-18) ----
    # x26 -> nmrf_lh_days[N_nmrf], followed by nmrf_pnl[N_nmrf][M]
    asm.ldr(5, SP, STK_N_NMRF)
    asm.cbz(5, "_m2_zero")

    # Save nmrf_lh_days ptr at [SP+STK_SCRATCH0], compute nmrf_pnl ptr at [SP+STK_SCRATCH1]
    asm.str(26, SP, STK_SCRATCH0)
    asm.add(6, 26, 5, shift_lsl=3)
    asm.str(6, SP, STK_SCRATCH1)  # nmrf_pnl base

    # Advance x26 past both nmrf_lh_days and nmrf_pnl: N_nmrf * (1 + M) * 8
    asm.ldr(7, SP, STK_NMRF_M)
    asm.add_imm(7, 7, 1)
    asm.mul(7, 5, 7)
    asm.add(26, 26, 7, shift_lsl=3)

    asm.movz(0, 0)
    asm.str(0, 27, 96)          # temp loop counter idx = 0

    asm.label("_m2_nmrf_loop")
    asm.ldr(5, 27, 96)          # idx
    asm.ldr(6, SP, STK_N_NMRF)
    asm.cmp(5, 6)
    asm.b_cond("hs", "_m2_agg")

    asm.ldr(0, SP, STK_SCRATCH1)  # cur nmrf_pnl row ptr
    asm.ldr(1, SP, STK_NMRF_M)    # M
    asm.ldr(2, SP, STK_PTR_ES)
    asm.ldr_d(0, SP, STK_Q_ES)
    asm.bl("_es_one_bucket")      # d0 = raw_es >= 0

    # Apply MAR33.16 horizon scaling if lh_days > 0: sqrt(max(lh, 20.0) / 10.0)
    asm.ldr(6, SP, STK_SCRATCH0)  # cur lh_ptr
    asm.ldr_d(1, 6, 0)
    asm.add_imm(6, 6, 8)
    asm.str(6, SP, STK_SCRATCH0)

    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_m2_no_lh")
    asm.ldr_d_lit(2, "c_twenty")
    asm.fmax_d(1, 1, 2)
    asm.ldr_d_lit(2, "c_ten")
    asm.fdiv_d(1, 1, 2)
    asm.fsqrt_d(1, 1)
    asm.fmul_d(0, 0, 1)

    asm.label("_m2_no_lh")
    asm.ldr(5, 27, 96)          # idx
    asm.ldr(7, SP, STK_PTR_NMRF)
    asm.str_d_reg_lsl3(0, 7, 5)
    asm.add_imm(5, 5, 1)
    asm.str(5, 27, 96)

    # Advance pnl_ptr by M * 8
    asm.ldr(6, SP, STK_SCRATCH1)
    asm.ldr(1, SP, STK_NMRF_M)
    asm.add(6, 6, 1, shift_lsl=3)
    asm.str(6, SP, STK_SCRATCH1)
    asm.b("_m2_nmrf_loop")

    # NEON 2-wide aggregation across (cr, eq, other) buckets (MAR33.17)
    asm.label("_m2_agg")
    # Credit idiosyncratic: [0 .. n_cr)
    asm.ldr(0, SP, STK_PTR_NMRF)
    asm.ldr(1, SP, STK_N_CR)
    asm.bl("_neon_sum_sq")      # d1 = cr_sq
    asm.fsqrt_d(2, 1)
    asm.str_d(2, 27, 104)       # out.ses_idio_cr

    # Equity idiosyncratic: [n_cr .. n_cr + n_eq)
    asm.ldr(0, SP, STK_PTR_NMRF)
    asm.ldr(2, SP, STK_N_CR)
    asm.add(0, 0, 2, shift_lsl=3)
    asm.ldr(1, SP, STK_N_EQ)
    asm.bl("_neon_sum_sq")      # d1 = eq_sq
    asm.fsqrt_d(2, 1)
    asm.str_d(2, 27, 112)       # out.ses_idio_eq

    # Non-idiosyncratic (rho = 0.6): [n_cr + n_eq .. N_nmrf)
    asm.ldr(0, SP, STK_PTR_NMRF)
    asm.ldr(2, SP, STK_N_CR)
    asm.ldr(3, SP, STK_N_EQ)
    asm.add(2, 2, 3)
    asm.add(0, 0, 2, shift_lsl=3)
    asm.ldr(1, SP, STK_N_OTH)
    asm.bl("_neon_sum_sq")      # d0 = s1, d1 = s2
    asm.fmul_d(0, 0, 0)         # s1^2
    asm.ldr_d_lit(2, "c_036")
    asm.fmul_d(0, 0, 2)         # 0.36 * s1^2
    asm.ldr_d_lit(3, "c_064")
    asm.fmadd_d(0, 1, 3, 0)     # other_sq = 0.36 * s1^2 + 0.64 * s2
    asm.fsqrt_d(2, 0)
    asm.str_d(2, 27, 120)       # out.ses_other

    # MAR33.17 adds the three separately rooted charges.
    asm.ldp_d(0, 1, 27, 104)
    asm.fadd_d(0, 0, 1)
    asm.fadd_d(0, 0, 2)
    asm.str_d(0, 27, 96)        # out.ses_total
    asm.b("_m3_plat")

    asm.label("_m2_zero")
    asm.movi_2d_zero(0)
    asm.str_q(0, 27, 96)        # ses_total = 0, ses_idio_cr = 0
    asm.str_q(0, 27, 112)       # ses_idio_eq = 0, ses_other = 0

    # ---- MODULE 3: P&L Attribution Test (PLAT, MAR32.34-42) ----
    asm.label("_m3_plat")
    asm.mov(0, 26)                  # hpl
    asm.add(1, 26, 23, shift_lsl=3)  # rtpl
    asm.mov(2, 23)                  # W
    asm.ldr(3, SP, STK_PTR_PH)
    asm.ldr(4, SP, STK_PTR_PR)
    asm.ldr(5, SP, STK_PTR_RH)
    asm.ldr(6, SP, STK_PTR_RR)
    asm.mov(7, 27)                  # out_desk_ptr
    asm.bl("_eval_plat")
    # Advance x26 past hpl + rtpl (2 * W * 8)
    asm.add(26, 26, 23, shift_lsl=4)

    # ---- MODULE 4: Regulatory VaR & ES Backtesting (MAR32.16-40) ----
    asm.mov(0, 26)                   # bt_pnl
    asm.add(1, 26, 23, shift_lsl=3)  # bt_var
    asm.add(2, 26, 23, shift_lsl=4)  # bt_es
    asm.mov(3, 23)                   # W
    asm.mov(4, 27)                   # out_desk_ptr
    asm.ldr_d(0, SP, STK_P_VAR)
    asm.bl("_eval_backtest")         # returns d0 = bt_multiplier
    # Advance x26 past bt_pnl + bt_var + bt_es (3 * W * 8)
    asm.add(26, 26, 23, shift_lsl=3)
    asm.add(26, 26, 23, shift_lsl=4)

    # ---- One-day IMCC and SES diagnostics, excluding rolling capital and DRC ----
    asm.ldr_d(1, 27, 32)  # imcc
    asm.ldr_d(2, 27, 96)  # ses_total
    asm.fmadd_d(3, 0, 1, 2)  # total_ima_capital = bt_mult * imcc + ses_total
    asm.fadd_d(4, 1, 2)      # es_base_capital = imcc + ses_total
    asm.str_d(3, 27, 240)
    asm.str_d(4, 27, 248)

    # Next desk
    asm.add_imm(27, 27, 256)
    asm.add_imm(28, 28, 1)
    asm.b("_desk_loop")

    # =========================================================================
    # Stop Kernel Timer, Write Output Header & Output File, Exit 0
    # =========================================================================
    asm.label("_desks_done")
    asm.isb()
    asm.mrs_cntvct(0)
    asm.ldr(1, SP, STK_T_START)
    asm.sub(0, 0, 1)  # elapsed ticks
    asm.mrs_cntfrq(1)

    # Populate 64-byte output header at x20
    out_magic = struct.unpack("<Q", b"FRTBIMO1")[0]
    asm.mov_imm64(2, out_magic)
    asm.str(2, 20, 0)
    asm.movz(2, 1)
    asm.str_w(2, 20, 8)    # version = 1
    asm.str_w(22, 20, 12)  # n_desks
    asm.str(0, 20, 16)     # kernel_ticks
    asm.str(1, 20, 24)     # cntfrq_hz
    asm.str(23, 20, 32)    # window_len
    asm.str(24, 20, 40)    # hist_len
    asm.movz(2, 0)
    asm.str(2, 20, 48)
    asm.str(2, 20, 56)

    # Write output file safely (TOCTOU-free alias check + EINTR/partial-write safe)
    asm.ldr(0, SP, STK_OUT_PATH)
    asm.mov(1, 20)
    asm.ldr(2, SP, STK_OUT_BYTES)
    asm.ldr(3, SP, STK_IN_DEV)
    asm.ldr(4, SP, STK_IN_INO)
    asm.bl("_write_file")

    emit_exit(asm, 0)

    # =========================================================================
    # Subroutines
    # =========================================================================
    emit_open_check_alias_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    _emit_ln_f64(asm)
    _emit_xlogx_ratio(asm)
    _emit_es_one_bucket(asm)
    _emit_lh_es_5buckets(asm)
    _emit_heapsort_pairs(asm)
    _emit_assign_midranks(asm)
    _emit_eval_plat(asm)
    _emit_eval_backtest(asm)
    _emit_neon_sum_sq(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="frtbima_arm64")


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    info = build_frtbima_binary(root / "dist" / "frtbima_arm64")
    print(
        f"Built {info['binary']}: {info['total_bytes']:,} bytes "
        f"({info['instruction_count']} ARM64 instructions, {info['rodata_bytes']} B rodata, "
        f"sha256={info['sha256'][:16]}...)"
    )
