/*
 * Symmetric C99 baseline for Basel III FRTB-IMA (BCBS MAR30-33).
 *
 * Implements the exact FIMA v1 binary wire protocol, TOCTOU-free input==output
 * aliasing protection, hardware CNTVCT_EL0 timing, and all 4 regulatory modules:
 *   1. Multi-horizon liquidity-adjusted ES (10/20/40/60/120d), rolling stress
 *      window selection, full/reduced scaling, and MAR33.15 IMCC.
 *   2. Non-Modellable Risk Factor (NMRF) Stress ES aggregation (MAR33.16-18).
 *   3. P&L Attribution Test (PLAT): midrank Spearman + 2-sample KS + MAR32.40 zone.
 *   4. VaR/ES backtesting: MAR32.9 multiplier, Kupiec POF, Christoffersen IND/CC,
 *      and Acerbi-Szekely Z1/Z2.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    double val;
    uint64_t idx;
} PairF64U64;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static double xlogx_ratio(uint64_t k, uint64_t n) {
    if (k == 0 || n == 0) return 0.0;
    return (double)k * log((double)k / (double)n);
}

static double es_one_bucket(const double *src_pnl, uint64_t n, double *scratch, double q_es) {
    double m = q_es * (double)n;
    uint64_t k = (uint64_t)floor(m);
    if (k >= n) k = n - 1;

    if (k == 0) {
        double best = -src_pnl[0];
        for (uint64_t i = 1; i < n; i++) {
            double v = -src_pnl[i];
            if (v > best) best = v;
        }
        return best > 0.0 ? best : 0.0;
    }

    if (k <= 31) {
        uint64_t K = k + 1;
        scratch[0] = -src_pnl[0];
        for (uint64_t idx = 1; idx < K; idx++) {
            double v = -src_pnl[idx];
            uint64_t pos = idx;
            while (pos > 0 && v > scratch[pos - 1]) {
                scratch[pos] = scratch[pos - 1];
                pos--;
            }
            scratch[pos] = v;
        }
        double thresh = scratch[k];
        for (uint64_t i = K; i < n; i++) {
            double v = -src_pnl[i];
            if (v > thresh) {
                uint64_t pos = k;
                while (pos > 0 && v > scratch[pos - 1]) {
                    scratch[pos] = scratch[pos - 1];
                    pos--;
                }
                scratch[pos] = v;
                thresh = scratch[k];
            }
        }
    } else {
        for (uint64_t i = 0; i < n; i++) {
            scratch[i] = -src_pnl[i];
        }
        uint64_t lo = 0, hi = n - 1;
        while (lo < hi) {
            uint64_t mid = (lo + hi) >> 1;
            double a = scratch[lo], b = scratch[mid], c = scratch[hi];
            double mn = a < b ? a : b;
            double mx = a > b ? a : b;
            double pivot = mn > (mx < c ? mx : c) ? mn : (mx < c ? mx : c);
            uint64_t i = lo, j = hi;
            for (;;) {
                while (scratch[i] > pivot) i++;
                while (scratch[j] < pivot) j--;
                if (i >= j) break;
                double tmp = scratch[i];
                scratch[i] = scratch[j];
                scratch[j] = tmp;
                i++;
                j--;
                if (i > j) break;
            }
            if (k <= j) {
                hi = j;
            } else {
                lo = j + 1;
            }
        }
        for (uint64_t idx = 1; idx < k; idx++) {
            double v = scratch[idx];
            uint64_t pos = idx;
            while (pos > 0 && v > scratch[pos - 1]) {
                scratch[pos] = scratch[pos - 1];
                pos--;
            }
            scratch[pos] = v;
        }
    }

    double sum = 0.0;
    for (uint64_t i = 0; i < k; i++) sum += scratch[i];
    double w = m - (double)k;
    double es = (sum + w * scratch[k]) / m;
    return es > 0.0 ? es : 0.0;
}

static inline double cascade(const double b[5]) {
    double a = b[0] * b[0] + 2.0 * (b[2] * b[2]);
    double c = b[1] * b[1] + 2.0 * (b[3] * b[3]);
    return sqrt(fma(6.0, b[4] * b[4], a + c));
}

static double lh_es_5buckets(
    const double *base,
    uint64_t W,
    uint64_t row_stride_doubles,
    double *scratch,
    double *out_buckets,
    double q_es
) {
    double b[5];
    for (int j = 0; j < 5; j++) {
        b[j] = es_one_bucket(base + (uint64_t)j * row_stride_doubles, W, scratch, q_es);
    }
    if (out_buckets != NULL) {
        for (int j = 0; j < 5; j++) out_buckets[j] = b[j];
    }
    return cascade(b);
}

static void heapsort_pairs(PairF64U64 *a, uint64_t n) {
    if (n < 2) return;
    for (uint64_t r = n >> 1; r > 0;) {
        r--;
        uint64_t cur = r;
        PairF64U64 root = a[cur];
        for (;;) {
            uint64_t child = (cur << 1) + 1;
            if (child >= n) break;
            if (child + 1 < n && a[child + 1].val > a[child].val) child++;
            if (a[child].val > root.val) {
                a[cur] = a[child];
                cur = child;
            } else {
                break;
            }
        }
        a[cur] = root;
    }
    for (uint64_t end = n - 1; end > 0; end--) {
        PairF64U64 max_el = a[0];
        PairF64U64 root = a[end];
        a[end] = max_el;
        uint64_t cur = 0;
        for (;;) {
            uint64_t child = (cur << 1) + 1;
            if (child >= end) break;
            if (child + 1 < end && a[child + 1].val > a[child].val) child++;
            if (a[child].val > root.val) {
                a[cur] = a[child];
                cur = child;
            } else {
                break;
            }
        }
        a[cur] = root;
    }
}

static void assign_midranks(const PairF64U64 *sorted_pairs, double *ranks, uint64_t W) {
    uint64_t p = 0;
    while (p < W) {
        double v = sorted_pairs[p].val;
        uint64_t q = p + 1;
        while (q < W && sorted_pairs[q].val == v) q++;
        double mid = 0.5 * (double)(p + q + 1);
        for (uint64_t t = p; t < q; t++) {
            ranks[sorted_pairs[t].idx] = mid;
        }
        p = q;
    }
}

static void eval_plat(
    const double *hpl,
    const double *rtpl,
    uint64_t W,
    PairF64U64 *ph,
    PairF64U64 *pr,
    double *rh,
    double *rr,
    uint8_t *out_desk
) {
    for (uint64_t i = 0; i < W; i++) {
        ph[i].val = hpl[i];
        ph[i].idx = i;
        pr[i].val = rtpl[i];
        pr[i].idx = i;
    }
    heapsort_pairs(ph, W);
    heapsort_pairs(pr, W);
    assign_midranks(ph, rh, W);
    assign_midranks(pr, rr, W);

    double rbar = 0.5 * (double)(W + 1);
    double sxy = 0.0, sxx = 0.0, syy = 0.0;
    for (uint64_t i = 0; i < W; i++) {
        double dh = rh[i] - rbar;
        double dr = rr[i] - rbar;
        sxy += dh * dr;
        sxx += dh * dh;
        syy += dr * dr;
    }
    double prod = sxx * syy;
    double spearman;
    if (prod > 0.0) {
        spearman = sxy / sqrt(prod);
        if (spearman > 1.0) spearman = 1.0;
        if (spearman < -1.0) spearman = -1.0;
    } else {
        spearman = NAN;
    }

    uint64_t i = 0, j = 0, max_diff = 0;
    while (i < W && j < W) {
        double vh = ph[i].val;
        double vr = pr[j].val;
        if (isnan(vh)) { i++; continue; }
        if (isnan(vr)) { j++; continue; }
        if (vh < vr) {
            while (i < W && ph[i].val == vh) i++;
        } else if (vh > vr) {
            while (j < W && pr[j].val == vr) j++;
        } else {
            while (i < W && ph[i].val == vh) i++;
            while (j < W && pr[j].val == vr) j++;
        }
        uint64_t diff = i >= j ? (i - j) : (j - i);
        if (diff > max_diff) max_diff = diff;
    }
    double pla_ks = (double)max_diff / (double)W;

    uint64_t zone;
    if (isnan(spearman) || spearman < 0.70 || pla_ks > 0.12) {
        zone = 2;
    } else if (spearman > 0.80 && pla_ks < 0.09) {
        zone = 0;
    } else {
        zone = 1;
    }

    memcpy(out_desk + 128, &spearman, 8);
    memcpy(out_desk + 136, &pla_ks, 8);
    memcpy(out_desk + 144, &zone, 8);
    memcpy(out_desk + 152, &max_diff, 8);
}

static double eval_backtest(
    const double *bt_pnl,
    const double *bt_var,
    const double *bt_es,
    uint64_t W,
    double p_var,
    uint8_t *out_desk
) {
    static const double MAR33_MULT[11] = {
        1.50, 1.50, 1.50, 1.50, 1.50, 1.70, 1.76, 1.83, 1.88, 1.92, 2.00
    };

    uint64_t x = 0, n00 = 0, n01 = 0, n10 = 0, n11 = 0;
    int prev_b = 0;
    double ratio_sum = 0.0;

    for (uint64_t t = 0; t < W; t++) {
        double loss = -bt_pnl[t];
        int b = (loss > bt_var[t]) ? 1 : 0;
        if (b) {
            x++;
            ratio_sum += loss / bt_es[t];
        }
        if (t > 0) {
            if (prev_b == 0) {
                if (b == 0) n00++;
                else n01++;
            } else {
                if (b == 0) n10++;
                else n11++;
            }
        }
        prev_b = b;
    }

    uint64_t bt_zone = (x <= 4) ? 0 : ((x <= 9) ? 1 : 2);
    double bt_mult = MAR33_MULT[x < 10 ? x : 10];

    double kupiec_lr;
    if (x == 0) {
        kupiec_lr = -2.0 * (double)W * log(1.0 - p_var);
    } else if (x == W) {
        kupiec_lr = -2.0 * (double)W * log(p_var);
    } else {
        double p_hat = (double)x / (double)W;
        kupiec_lr = 2.0 * (
            (double)x * log(p_hat / p_var)
            + (double)(W - x) * log((1.0 - p_hat) / (1.0 - p_var))
        );
    }
    if (kupiec_lr < 0.0) kupiec_lr = 0.0;

    uint64_t t_tr = W - 1;
    double l0 = xlogx_ratio(n00 + n10, t_tr) + xlogx_ratio(n01 + n11, t_tr);
    double l1 = xlogx_ratio(n00, n00 + n01)
              + xlogx_ratio(n01, n00 + n01)
              + xlogx_ratio(n10, n10 + n11)
              + xlogx_ratio(n11, n10 + n11);
    double c_ind_lr = 2.0 * (l1 - l0);
    if (c_ind_lr < 0.0) c_ind_lr = 0.0;
    double c_cc_lr = kupiec_lr + c_ind_lr;

    double z1 = (x > 0) ? (1.0 - ratio_sum / (double)x) : NAN;
    double z2 = 1.0 - ratio_sum / ((double)W * p_var);

    uint64_t n00_01 = (n00 << 32) | n01;
    uint64_t n10_11 = (n10 << 32) | n11;

    memcpy(out_desk + 160, &x, 8);
    memcpy(out_desk + 168, &bt_zone, 8);
    memcpy(out_desk + 176, &bt_mult, 8);
    memcpy(out_desk + 184, &kupiec_lr, 8);
    memcpy(out_desk + 192, &c_ind_lr, 8);
    memcpy(out_desk + 200, &c_cc_lr, 8);
    memcpy(out_desk + 208, &z1, 8);
    memcpy(out_desk + 216, &z2, 8);
    memcpy(out_desk + 224, &n00_01, 8);
    memcpy(out_desk + 232, &n10_11, 8);

    return bt_mult;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd_in;
    do {
        fd_in = open(in_path, O_RDONLY);
    } while (fd_in < 0 && errno == EINTR);
    if (fd_in < 0) return 2;

    struct stat st_in;
    while (fstat(fd_in, &st_in) != 0) {
        if (errno != EINTR) { close(fd_in); return 2; }
    }

    struct stat st_out_early;
    if (stat(out_path, &st_out_early) == 0 &&
        st_out_early.st_dev == st_in.st_dev &&
        st_out_early.st_ino == st_in.st_ino) {
        close(fd_in);
        return 7;
    }

    if (st_in.st_size < 64) { close(fd_in); return 2; }
    size_t in_size = (size_t)st_in.st_size;
    const uint8_t *in_buf = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    close(fd_in);
    if (in_buf == MAP_FAILED) return 2;

    if (memcmp(in_buf, "FRTBIMA1", 8) != 0) return 3;
    uint32_t ver, flags, n_desks, W, H, stride, n_cr, n_eq, n_oth, M;
    double es_alpha, var_alpha;
    memcpy(&ver, in_buf + 8, 4);
    memcpy(&flags, in_buf + 12, 4);
    memcpy(&n_desks, in_buf + 16, 4);
    memcpy(&W, in_buf + 20, 4);
    memcpy(&H, in_buf + 24, 4);
    memcpy(&stride, in_buf + 28, 4);
    memcpy(&n_cr, in_buf + 32, 4);
    memcpy(&n_eq, in_buf + 36, 4);
    memcpy(&n_oth, in_buf + 40, 4);
    memcpy(&M, in_buf + 44, 4);
    memcpy(&es_alpha, in_buf + 48, 8);
    memcpy(&var_alpha, in_buf + 56, 8);

    uint64_t n_nmrf = (uint64_t)n_cr + (uint64_t)n_eq + (uint64_t)n_oth;
    if (ver != 1 || flags != 0 || n_desks < 1 || W < 2 || H < W || stride < 1) return 3;
    if (n_nmrf > 0 && M < 1) return 3;
    if (!(es_alpha > 0.0 && es_alpha < 1.0) || !(var_alpha > 0.0 && var_alpha < 1.0)) return 3;

    if (1.0 - es_alpha == 1.0 || 1.0 - var_alpha == 1.0) return 3;
    uint64_t base = 15ULL * W + 5ULL * H + 5ULL;
    uint64_t available = (in_size - 64) / 8 / n_desks;
    if (available < base || n_nmrf > (available - base) / (1ULL + M)) return 3;
    uint64_t per_desk_dbl = base + n_nmrf * (1ULL + M);
    uint64_t expected_in = 64ULL + (uint64_t)n_desks * per_desk_dbl * 8ULL;
    if ((uint64_t)in_size != expected_in) return 3;

    size_t out_size = 64ULL + (size_t)n_desks * 256ULL;
    uint8_t *out_buf = calloc(1, out_size);
    if (!out_buf) return 6;

    uint64_t max_wm = W > M ? W : M;
    double *es_buf = malloc((max_wm + 2) * sizeof(double));
    PairF64U64 *ph = malloc(W * sizeof(PairF64U64));
    PairF64U64 *pr = malloc(W * sizeof(PairF64U64));
    double *rh = malloc(W * sizeof(double));
    double *rr = malloc(W * sizeof(double));
    double *nmrf_ises = malloc((n_nmrf + 2) * sizeof(double));
    if (!es_buf || !ph || !pr || !rh || !rr || !nmrf_ises) return 6;

    double q_es = 1.0 - es_alpha;
    double p_var = 1.0 - var_alpha;

    uint64_t t0 = read_cntvct();
    const double *cur = (const double *)(in_buf + 64);

    for (uint32_t d = 0; d < n_desks; d++) {
        uint8_t *out_d = out_buf + 64 + (size_t)d * 256;

        // Module 1: Multi-Horizon ES
        double b_fc[5];
        double es_fc = lh_es_5buckets(cur, W, W, es_buf, b_fc, q_es);
        cur += 5ULL * W;

        double es_rc = lh_es_5buckets(cur, W, W, es_buf, NULL, q_es);
        cur += 5ULL * W;

        double best_es_rs = -1.0;
        uint64_t best_start = 0;
        double cutoff[5], cached[5];
        int daily = stride == 1 && (uint64_t)(q_es * W) == 6;
        for (uint64_t s = 0; s + W <= H; s += stride) {
            double es_w;
            if (daily) {
                for (int j = 0; j < 5; ++j) {
                    const double *row = cur + s + (uint64_t)j * H;
                    if (s && ((row[-1] > cutoff[j] && row[W-1] > cutoff[j])
                              || row[-1] == row[W-1])) continue;
                    cached[j] = es_one_bucket(row, W, es_buf, q_es);
                    cutoff[j] = -es_buf[6];
                }
                es_w = cascade(cached);
            } else {
                es_w = lh_es_5buckets(cur + s, W, H, es_buf, NULL, q_es);
            }
            if (es_w > best_es_rs) {
                best_es_rs = es_w;
                best_start = s;
            }
        }
        cur += 5ULL * H;

        if (es_rc == 0.0 && (es_fc > 0.0 || best_es_rs > 0.0)) return 3;
        double ratio = (es_rc > 0.0) ? fmax(1.0, es_fc / es_rc) : 0.0;
        double es_scaled = best_es_rs * ratio;

        double class_sum = 0.0;
        for (int i = 0; i < 5; i++) {
            double v = cur[i];
            if (v > 0.0) class_sum += v;
        }
        cur += 5;
        double imcc = (class_sum > 0.0) ? (0.5 * (es_scaled + class_sum)) : es_scaled;

        memcpy(out_d + 0, &es_fc, 8);
        memcpy(out_d + 8, &es_rc, 8);
        memcpy(out_d + 16, &best_es_rs, 8);
        memcpy(out_d + 24, &es_scaled, 8);
        memcpy(out_d + 32, &imcc, 8);
        memcpy(out_d + 40, &best_start, 8);
        memcpy(out_d + 48, b_fc, 40);
        memcpy(out_d + 88, &ratio, 8);

        // Module 2: NMRF SES
        double ses_total = 0.0, ses_cr = 0.0, ses_eq = 0.0, ses_oth = 0.0;
        if (n_nmrf > 0) {
            const double *lh_arr = cur;
            cur += n_nmrf;
            const double *npnl = cur;
            cur += n_nmrf * M;
            for (uint64_t idx = 0; idx < n_nmrf; idx++) {
                double raw_es = es_one_bucket(npnl + idx * M, M, es_buf, q_es);
                double lh = lh_arr[idx];
                if (lh > 0.0) {
                    double lh_eff = lh >= 20.0 ? lh : 20.0;
                    nmrf_ises[idx] = raw_es * sqrt(lh_eff / 10.0);
                } else {
                    nmrf_ises[idx] = raw_es;
                }
            }
            double cr_sq = 0.0, eq_sq = 0.0, s1 = 0.0, s2 = 0.0;
            for (uint64_t i = 0; i < n_cr; i++) cr_sq += nmrf_ises[i] * nmrf_ises[i];
            for (uint64_t i = 0; i < n_eq; i++) {
                double v = nmrf_ises[n_cr + i];
                eq_sq += v * v;
            }
            for (uint64_t i = 0; i < n_oth; i++) {
                double v = nmrf_ises[n_cr + n_eq + i];
                s1 += v;
                s2 += v * v;
            }
            double other_sq = 0.36 * s1 * s1 + 0.64 * s2;
            ses_cr = sqrt(cr_sq);
            ses_eq = sqrt(eq_sq);
            ses_oth = sqrt(other_sq);
            ses_total = ses_cr + ses_eq + ses_oth;
        }
        memcpy(out_d + 96, &ses_total, 8);
        memcpy(out_d + 104, &ses_cr, 8);
        memcpy(out_d + 112, &ses_eq, 8);
        memcpy(out_d + 120, &ses_oth, 8);

        // Module 3: PLAT
        const double *hpl = cur;
        cur += W;
        const double *rtpl = cur;
        cur += W;
        eval_plat(hpl, rtpl, W, ph, pr, rh, rr, out_d);

        // Module 4: Backtesting
        const double *bt_pnl = cur;
        cur += W;
        const double *bt_var = cur;
        cur += W;
        const double *bt_es = cur;
        cur += W;
        double bt_mult = eval_backtest(bt_pnl, bt_var, bt_es, W, p_var, out_d);

        double total_cap = bt_mult * imcc + ses_total;
        double base_cap = imcc + ses_total;
        memcpy(out_d + 240, &total_cap, 8);
        memcpy(out_d + 248, &base_cap, 8);
    }

    uint64_t t1 = read_cntvct();
    uint64_t ticks = t1 - t0;
    uint64_t frq = read_cntfrq();
    uint64_t w64 = W, h64 = H;

    memcpy(out_buf + 0, "FRTBIMO1", 8);
    memcpy(out_buf + 8, &ver, 4);
    memcpy(out_buf + 12, &n_desks, 4);
    memcpy(out_buf + 16, &ticks, 8);
    memcpy(out_buf + 24, &frq, 8);
    memcpy(out_buf + 32, &w64, 8);
    memcpy(out_buf + 40, &h64, 8);

    // TOCTOU-free output open (NO O_TRUNC), fstat alias check, ftruncate, full write
    int fd_out;
    do {
        fd_out = open(out_path, O_WRONLY | O_CREAT, 0644);
    } while (fd_out < 0 && errno == EINTR);
    if (fd_out < 0) return 4;

    struct stat st_out;
    while (fstat(fd_out, &st_out) != 0) {
        if (errno != EINTR) { close(fd_out); return 4; }
    }
    if (st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
        close(fd_out);
        return 7;
    }
    while (ftruncate(fd_out, 0) != 0) {
        if (errno != EINTR) { close(fd_out); return 5; }
    }

    size_t written = 0;
    while (written < out_size) {
        ssize_t r = write(fd_out, out_buf + written, out_size - written);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd_out);
            return 5;
        }
        if (r == 0) { close(fd_out); return 5; }
        written += (size_t)r;
    }
    close(fd_out);

    free(nmrf_ises);
    free(rr);
    free(rh);
    free(pr);
    free(ph);
    free(es_buf);
    free(out_buf);
    munmap((void *)in_buf, in_size);
    return 0;
}
