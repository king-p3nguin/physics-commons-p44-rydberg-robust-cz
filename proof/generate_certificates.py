#!/usr/bin/env python3
"""Generate full-circle zero-gap Paley-Wiener dual certificates for Problem 44.

Run with single-threaded BLAS before Python starts to avoid OpenBLAS fork deadlocks:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3 \
        proof/generate_certificates.py --T 14.3150 --mode tol --out proof/cert_T14.3150_tol.json
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from export_pulse import load_pulse_txt  # noqa: E402

S2 = math.sqrt(2.0)

# Globals initialized once in parent before Pool fork (read-only in workers)
G_SIGMA = 0.0
G_MODE = "tol"
G_TIER_ALPHAS = []
G_TIER_CFG = []
G_TIER_PMAT = []
G_TIER_DA = []
G_P_BASE = ()
G_D1_1 = ()
G_D1_2 = ()


def extract_wkb_peaks(ref_pulse_path: Path, a_max: float = 260.0) -> tuple[float, np.ndarray]:
    """Extract equioscillation peak locations of |h_ref(alpha)| from the incumbent pulse."""
    t_ref, _, phis = load_pulse_txt(ref_pulse_path)
    dt = t_ref / len(phis)
    ep = np.exp(1j * np.asarray(phis, dtype=np.float64))
    epc = np.conj(ep)

    a_scan = np.linspace(0.0, a_max, int(a_max * 200) + 1)
    p0 = np.ones(len(a_scan), dtype=np.complex128)
    p1 = np.zeros(len(a_scan), dtype=np.complex128)
    th = 0.5 * dt * a_scan
    c = np.cos(th)
    s = np.sin(th)
    for k in range(len(ep)):
        g01 = -1j * ep[k] * s
        g10 = -1j * epc[k] * s
        p0, p1 = c * p0 + g01 * p1, g10 * p0 + c * p1
    mag = np.abs(p0)
    idx = np.where((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]) & (mag[1:-1] > 0.99))[0] + 1
    da = a_scan[1] - a_scan[0]
    peaks = np.array(
        [
            a_scan[i] + 0.5 * (mag[i - 1] - mag[i + 1]) / (mag[i - 1] - 2.0 * mag[i] + mag[i + 1]) * da
            for i in idx
        ],
        dtype=np.float64,
    )
    return t_ref, peaks


def ic_is_float(p: int, b: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute I_c(p, b) = int_0^sigma w^p cos(b w) dw and I_s(p, b) = int_0^sigma w^p sin(b w) dw."""
    b = np.asarray(b, dtype=np.float64)
    bs = b * sigma
    small = np.abs(bs) < 0.5
    ic_out = np.empty_like(b)
    is_out = np.empty_like(b)
    if np.any(small):
        x = bs[small]
        x2 = x * x
        ic = np.zeros_like(x)
        is_ = np.zeros_like(x)
        tc = np.ones_like(x)
        ts = x.copy()
        for m in range(14):
            ic += tc / (p + 2 * m + 1)
            is_ += ts / (p + 2 * m + 2)
            tc *= -x2 / ((2 * m + 1) * (2 * m + 2))
            ts *= -x2 / ((2 * m + 2) * (2 * m + 3))
        ic_out[small] = (sigma ** (p + 1)) * ic
        is_out[small] = (sigma ** (p + 1)) * is_
    big = ~small
    if np.any(big):
        bb = b[big]
        u = bb * sigma
        cu, su = np.cos(u), np.sin(u)
        ib = 1.0 / bb
        cp = su * ib
        sp = (1.0 - cu) * ib
        for k in range(1, p + 1):
            sk = sigma ** k
            cp, sp = sk * su * ib - (k * ib) * sp, -sk * cu * ib + (k * ib) * cp
        ic_out[big], is_out[big] = cp, sp
    return ic_out, is_out


def f3_ub_float(lam: np.ndarray, sigma: float) -> float:
    """Analytic L^2 upper bound on ||F_lambda'''||_{L^2([0, sigma])}."""
    l_norms = [math.sqrt((sigma ** (2 * p + 1)) / (2 * p + 1)) for p in range(4)]

    def tub(a: float, c0: float, c1: float, c2: float, c3: float) -> float:
        return (
            c0 * (a ** 3 * l_norms[0])
            + c1 * (3.0 * a ** 2 * l_norms[0] + a ** 3 * l_norms[1])
            + c2 * (6.0 * a * l_norms[0] + 6.0 * a ** 2 * l_norms[1] + a ** 3 * l_norms[2])
            + c3 * (6.0 * l_norms[0] + 18.0 * a * l_norms[1] + 9.0 * a ** 2 * l_norms[2] + a ** 3 * l_norms[3])
        )

    return tub(1.0, math.hypot(lam[2], lam[3]), math.hypot(lam[4], lam[5]), abs(lam[6]), abs(lam[7])) + tub(
        S2, math.hypot(lam[8], lam[9]), math.hypot(lam[10], lam[11]), abs(lam[12]), abs(lam[13])
    )


def solve_witness_tier(th0: float, ti: int):
    """Solve the continuous-frequency WKB-atom + cosine-residual L1 dual via IRLS."""
    sigma = G_SIGMA
    al = G_TIER_ALPHAS[ti]
    r_cnt = len(al)
    n_opt, n_ev, n_irls, eps_min = G_TIER_CFG[ti]
    p_ev = G_TIER_PMAT[ti]
    p_opt = p_ev[:n_opt]
    da_vec = G_TIER_DA[ti]

    p10, p11, p12, p13, p20, p21, p22, p23 = [x[:n_ev] for x in G_P_BASE]
    e1 = complex(math.cos(th0), math.sin(th0))
    e2 = complex(math.cos(2.0 * th0), math.sin(2.0 * th0))

    ck = np.zeros((n_ev, 14), dtype=np.complex128)
    ck[0, 0] = 1.0
    ck[0, 1] = 1j
    ck[:, 2] = p10
    ck[:, 3] = 1j * p10
    ck[:, 4] = p11
    ck[:, 5] = 1j * p11
    ck[:, 6] = e1 * p12
    ck[:, 7] = e1 * p13
    ck[:, 8] = p20
    ck[:, 9] = 1j * p20
    ck[:, 10] = p21
    ck[:, 11] = 1j * p21
    ck[:, 12] = -e2 * p22
    ck[:, 13] = -e2 * p23

    dk = np.array(
        [
            0.0,
            0.0,
            G_D1_1[0],
            1j * G_D1_1[0],
            G_D1_1[1],
            1j * G_D1_1[1],
            e1 * G_D1_1[2],
            e1 * G_D1_1[3],
            G_D1_2[0],
            1j * G_D1_2[0],
            G_D1_2[1],
            1j * G_D1_2[1],
            -e2 * G_D1_2[2],
            -e2 * G_D1_2[3],
        ],
        dtype=np.complex128,
    )
    b = np.array(
        [1.0, 0.0, math.cos(th0), math.sin(th0), 0.0, 0.0, 0.0, 0.0, -math.cos(2.0 * th0), -math.sin(2.0 * th0), 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    ck_re = ck[:n_opt].real
    ck_im = ck[:n_opt].imag
    dk_re = dk.real
    dk_im = dk.imag
    tail_pen = 2.0 * sigma / (math.pi ** 2 * (n_opt - 0.5))

    wc = np.ones(n_opt)
    ww = np.ones(r_cnt)
    wtail = 1.0
    best_obj = 1e18
    best_sol = None

    for it in range(n_irls):
        eps_irls = max(eps_min, 1e-2 * (0.78 ** it))
        h_ll = (
            ck_re.T @ (ck_re * wc[:, None])
            + ck_im.T @ (ck_im * wc[:, None])
            + (np.outer(dk_re, dk_re) + np.outer(dk_im, dk_im)) * (wtail * tail_pen ** 2)
        )
        h_ll[np.diag_indices(14)] += 1e-12
        try:
            if r_cnt > 0:
                p_w = p_opt * wc[:, None]
                h_ww = p_opt.T @ p_w + np.outer(da_vec, da_vec) * (wtail * tail_pen ** 2)
                h_ww[np.diag_indices(r_cnt)] += ww
                h_l_wr = -(ck_re.T @ p_w) + np.outer(dk_re, da_vec) * (wtail * tail_pen ** 2)
                h_l_wi = -(ck_im.T @ p_w) + np.outer(dk_im, da_vec) * (wtail * tail_pen ** 2)
                chol = np.linalg.cholesky(h_ww)
                y_mat = np.linalg.solve(chol, np.hstack([h_l_wr.T, h_l_wi.T]))
                yr, yi = y_mat[:, :14], y_mat[:, 14:]
                schur = h_ll - yr.T @ yr - yi.T @ yi
                lam = np.linalg.solve(schur, b)
                denom = float(b @ lam)
                if not math.isfinite(denom) or abs(denom) < 1e-12:
                    break
                lam /= denom
                w_re = -np.linalg.solve(chol.T, yr @ lam)
                w_im = -np.linalg.solve(chol.T, yi @ lam)
                c_abs = np.hypot(ck_re @ lam - p_opt @ w_re, ck_im @ lam - p_opt @ w_im)
                w_abs = np.hypot(w_re, w_im)
                r_sig_abs = math.hypot(float(dk_re @ lam + da_vec @ w_re), float(dk_im @ lam + da_vec @ w_im))
            else:
                lam = np.linalg.solve(h_ll, b)
                denom = float(b @ lam)
                if not math.isfinite(denom) or abs(denom) < 1e-12:
                    break
                lam /= denom
                w_re = np.zeros(0)
                w_im = np.zeros(0)
                c_abs = np.hypot(ck_re @ lam, ck_im @ lam)
                w_abs = np.zeros(0)
                r_sig_abs = math.hypot(float(dk_re @ lam), float(dk_im @ lam))
        except np.linalg.LinAlgError:
            break

        obj = float(np.sum(w_abs) + np.sum(c_abs)) + tail_pen * r_sig_abs
        if obj < best_obj:
            best_obj = obj
            best_sol = (lam.copy(), w_re.copy(), w_im.copy())
        wc = 1.0 / np.hypot(c_abs, eps_irls)
        if r_cnt > 0:
            ww = 1.0 / np.hypot(w_abs, eps_irls)
        wtail = 1.0 / math.hypot(tail_pen * r_sig_abs, eps_irls)

    if best_sol is None:
        return 0.0, 0.0, None

    lam, w_re, w_im = best_sol
    w_cplx = w_re + 1j * w_im
    c_all = ck @ lam - (p_ev @ w_cplx if r_cnt > 0 else 0.0)
    r1_sig = complex(dk @ lam + (float(da_vec @ w_re) + 1j * float(da_vec @ w_im) if r_cnt > 0 else 0.0))
    s3_sqrt = f3_ub_float(lam, sigma) + (float(np.sum(np.abs(w_cplx) * (al ** 3))) * math.sqrt(sigma) if r_cnt > 0 else 0.0)
    tail_ub = (
        2.0 * sigma * abs(r1_sig) / (math.pi ** 2 * (n_ev - 1))
        + math.sqrt(2.0 / sigma) * ((sigma / math.pi) ** 3) * s3_sqrt / math.sqrt(5.0 * (n_ev - 1) ** 5)
    )
    tv = float(np.sum(np.abs(w_cplx)) + np.sum(np.abs(c_all))) + tail_ub

    l23 = math.hypot(lam[2], lam[3])
    l89 = math.hypot(lam[8], lam[9])
    if G_MODE == "tol":
        eps_s, eps_d = 1e-5, 1e-8
        l89_tan = abs(lam[8] * math.sin(2.0 * th0) - lam[9] * math.cos(2.0 * th0))
        td0 = (
            0.5 * eps_s ** 2 * l23
            + eps_d * math.hypot(lam[4], lam[5])
            + abs(lam[6]) * ((eps_s + 0.5 * eps_s ** 2) * sigma ** 2 + eps_d ** 2)
            + abs(lam[7]) * ((eps_s + 0.5 * eps_s ** 2) * sigma ** 3 + 3.0 * S2 * eps_d * sigma ** 2)
            + 0.5 * eps_s ** 2 * l89
            + eps_s * l89_tan
            + S2 * eps_d * math.hypot(lam[10], lam[11])
            + abs(lam[12]) * ((eps_s + 2.0 * eps_d) * sigma ** 2 + 2.0 * eps_d ** 2)
            + abs(lam[13]) * ((eps_s + 2.0 * eps_d) * sigma ** 3 + 6.0 * eps_d * sigma ** 2)
        )
        extra_lin = 2.0 * l89 * eps_s
    else:
        td0 = 0.0
        extra_lin = 0.0

    d1 = abs(-lam[2] * math.sin(th0) + lam[3] * math.cos(th0) + 2.0 * (lam[8] * math.sin(2.0 * th0) - lam[9] * math.cos(2.0 * th0)))
    a_lin = d1 + extra_lin + sigma ** 2 * (abs(lam[6]) + 2.0 * abs(lam[12])) + sigma ** 3 * (abs(lam[7]) + 2.0 * abs(lam[13]))
    a_quad = 0.5 * (l23 + 4.0 * l89)
    margin = (1.0 - td0) - tv
    if margin <= 0.0:
        return (1.0 - td0) / tv, 0.0, None
    d_max = (-a_lin + math.sqrt(a_lin * a_lin + 4.0 * a_quad * margin)) / (2.0 * a_quad)
    return (1.0 - td0) / tv, d_max, (ti, th0, d_max, lam, w_re, w_im, (1.0 - td0) / tv, 1.0 / tv)


def cover_segment(args):
    """Adaptively march a zero-gap covering across [lo, hi]."""
    lo, hi, start_tier = args
    witnesses = []
    pos = lo
    cur_tier = start_tier
    while pos < hi:
        best = None
        for ti in range(cur_tier, len(G_TIER_CFG)):
            lb, d_max, wit = solve_witness_tier(pos, ti)
            if wit is not None:
                if ti == len(G_TIER_CFG) - 1 or lb > 1.03 or (ti == 2 and lb > 1.008):
                    best = wit
                    cur_tier = ti
                    break
                if best is None or d_max > best[2]:
                    best = wit
        if best is None:
            raise RuntimeError(f"Failed to certify at th0 = {pos / math.pi:.7f}*pi")
        ti_used, th_c, d_max, _, _, _, lb_val, _ = best
        witnesses.append(best)
        cov_right = th_c + 0.96 * d_max
        if cov_right >= hi:
            break
        cand_pos = min(hi, cov_right + 0.78 * d_max)
        next_tier = ti_used - 1 if (ti_used > 0 and lb_val > 1.25) else ti_used
        best2 = None
        for ti in range(next_tier, len(G_TIER_CFG)):
            lb2, dm2, w2 = solve_witness_tier(cand_pos, ti)
            if w2 is not None and (cand_pos - 0.96 * dm2) <= cov_right:
                if ti == len(G_TIER_CFG) - 1 or lb2 > 1.03 or (ti == 2 and lb2 > 1.008):
                    best2 = w2
                    cur_tier = ti
                    break
                if best2 is None or dm2 > best2[2]:
                    best2 = w2
        if best2 is not None and (best2[1] - 0.96 * best2[2]) <= cov_right:
            witnesses.append(best2)
            cov_right = best2[1] + 0.96 * best2[2]
            if cov_right >= hi:
                break
            pos = min(hi, cov_right)
            cur_tier = best2[0]
            if cur_tier > 0 and best2[6] > 1.25:
                cur_tier -= 1
        else:
            pos = cov_right
            cur_tier = ti_used
    return witnesses


def main():
    global G_SIGMA, G_MODE, G_TIER_ALPHAS, G_TIER_CFG, G_TIER_PMAT, G_TIER_DA, G_P_BASE, G_D1_1, G_D1_2

    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=str, required=True, help="Exact decimal duration T, e.g. 14.3150")
    parser.add_argument("--mode", choices=["tol", "exact"], default="tol")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ref", type=Path, default=ROOT / "ref_1024.txt")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()

    t_val = float(args.T)
    G_SIGMA = 0.5 * t_val
    G_MODE = args.mode
    kn_step = math.pi / G_SIGMA

    t_ref, peaks_ref = extract_wkb_peaks(args.ref)
    scaled_pks = peaks_ref * (t_ref / t_val)

    def clean_alphas(arr):
        if len(arr) == 0:
            return np.zeros(0, dtype=np.float64)
        a = np.unique(np.asarray(arr, dtype=np.float64))
        return a[np.abs(a / kn_step - np.round(a / kn_step)) > 1e-4]

    # Use tighter high-tier resolution when T > 14.3155
    if t_val <= 14.3152:
        G_TIER_ALPHAS = [
            clean_alphas([]),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:50]])),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:150]])),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:300]])),
        ]
        G_TIER_CFG = [(300, 1000, 45, 1e-7), (600, 1500, 65, 1e-8), (1100, 2200, 80, 1e-8), (1600, 3000, 95, 1e-8)]
    else:
        G_TIER_ALPHAS = [
            clean_alphas([]),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:50]])),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:160]])),
            clean_alphas(np.concatenate([[1.0, S2], scaled_pks[:380]])),
        ]
        G_TIER_CFG = [(300, 1000, 45, 1e-7), (600, 1500, 65, 1e-8), (1200, 2500, 85, 1e-8), (1800, 4000, 105, 1e-8)]

    n_max = max(cfg[1] for cfg in G_TIER_CFG)
    kn_all = np.arange(n_max, dtype=np.float64) * kn_step
    fac_all = np.full(n_max, 2.0 / G_SIGMA)
    fac_all[0] = 1.0 / G_SIGMA
    sign_all = np.where((np.arange(n_max) % 2) == 0, 1.0, -1.0)

    def cos_proj_all(a: float, p: int, is_sin: bool) -> np.ndarray:
        if is_sin:
            _, s1 = ic_is_float(p, a + kn_all, G_SIGMA)
            _, s2_ = ic_is_float(p, a - kn_all, G_SIGMA)
            return fac_all * 0.5 * (s1 + s2_)
        c1, _ = ic_is_float(p, a + kn_all, G_SIGMA)
        c2, _ = ic_is_float(p, a - kn_all, G_SIGMA)
        return fac_all * 0.5 * (c1 + c2)

    G_P_BASE = (
        cos_proj_all(1.0, 0, False),
        -cos_proj_all(1.0, 1, True),
        -cos_proj_all(1.0, 2, False),
        cos_proj_all(1.0, 3, True),
        cos_proj_all(S2, 0, False),
        -cos_proj_all(S2, 1, True),
        -cos_proj_all(S2, 2, False),
        cos_proj_all(S2, 3, True),
    )

    def d1_at(a: float, w: float):
        c, s = math.cos(a * w), math.sin(a * w)
        return (-a * s, -s - a * w * c, -2.0 * w * c + a * w * w * s, 3.0 * w * w * s + a * w * w * w * c)

    G_D1_1 = d1_at(1.0, G_SIGMA)
    G_D1_2 = d1_at(S2, G_SIGMA)

    G_TIER_PMAT = []
    G_TIER_DA = []
    for ti, al in enumerate(G_TIER_ALPHAS):
        n_ev = G_TIER_CFG[ti][1]
        r_cnt = len(al)
        if r_cnt > 0:
            sin_as = np.sin(al * G_SIGMA)
            p_ev = np.empty((n_ev, r_cnt), dtype=np.float64)
            p_ev[0, :] = sin_as / (al * G_SIGMA)
            p_ev[1:, :] = (
                (2.0 / G_SIGMA)
                * sign_all[1:n_ev, None]
                * (al * sin_as)[None, :]
                / (al[None, :] ** 2 - kn_all[1:n_ev, None] ** 2)
            )
            G_TIER_PMAT.append(p_ev)
            G_TIER_DA.append(al * sin_as)
        else:
            G_TIER_PMAT.append(np.zeros((n_ev, 0), dtype=np.float64))
            G_TIER_DA.append(np.zeros(0, dtype=np.float64))

    splits_pi = [
        0.0, 0.45, 0.85, 0.925, 0.938, 0.9405,
        0.94095, 0.94110, 0.94120, 0.94127, 0.94132, 0.94136,
        0.94140, 0.94145, 0.94152, 0.94162, 0.94178, 0.9421,
        0.946, 0.965, 1.0,
    ]
    jobs = []
    for i in range(len(splits_pi) - 1):
        a, b = splits_pi[i] * math.pi, splits_pi[i + 1] * math.pi
        mid_pi = 0.5 * (splits_pi[i] + splits_pi[i + 1])
        if 0.9410 <= mid_pi <= 0.9418:
            st = 3
        elif 0.9390 <= mid_pi <= 0.9440:
            st = 2
        elif 0.9350 <= mid_pi <= 0.9500:
            st = 1
        else:
            st = 0
        jobs.append((a, b, st))

    t0 = time.monotonic()
    print(f"Generating {args.mode} certificate at T={args.T} on {args.workers} workers...", flush=True)
    with Pool(args.workers) as pool:
        chunks = pool.map(cover_segment, jobs)
    all_wits = [w for ch in chunks for w in ch]
    all_wits.sort(key=lambda w: w[1])
    elapsed = time.monotonic() - t0

    tier_cnts = [sum(1 for w in all_wits if w[0] == ti) for ti in range(len(G_TIER_CFG))]
    min_lb = min(w[6] for w in all_wits)
    print(f"Generated {len(all_wits)} witnesses in {elapsed:.1f}s (tiers={tier_cnts}, f64 min LB={min_lb:.6f})", flush=True)

    payload = {
        "T_str": args.T,
        "mode": args.mode,
        "tiers": [
            {"N_eval": G_TIER_CFG[ti][1], "alphas": [float(x) for x in G_TIER_ALPHAS[ti]]}
            for ti in range(len(G_TIER_CFG))
        ],
        "witnesses": [
            {
                "tier": int(w[0]),
                "th0": float(w[1]),
                "lam": [float(x) for x in w[3]],
                "w_re": [float(x) for x in w[4]],
                "w_im": [float(x) for x in w[5]],
            }
            for w in all_wits
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Saved certificate to {args.out} ({args.out.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
