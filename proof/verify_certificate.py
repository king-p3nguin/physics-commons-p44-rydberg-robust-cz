#!/usr/bin/env python3
"""Independent 30-digit outward-rounded interval verifier for Paley-Wiener certificates.

Reads ONLY a saved JSON certificate file (no optimization code, no reference pulse,
no numerical quadrature). Verifies every witness in outward-rounded mpmath.iv interval
arithmetic and checks zero-gap coverage of [0, pi] (and hence (-pi, pi] by conjugation).

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /usr/bin/python3 \
        proof/verify_certificate.py proof/cert_T14.3150_tol.json --pure-check-worst
"""
import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np

# Shared read-only tables initialized in parent before fork
G_T_STR = ""
G_MODE = "tol"
G_TIERS = []
G_P_BASE_IV = []
G_D1_1_IV = ()
G_D1_2_IV = ()
G_LS_IV = []
G_TIER_PMAT_IV_F = []


def iv_ic_is(p: int, b_val, s_val):
    """Outward-rounded interval evaluation of int_0^s w^p {cos,sin}(b w) dw."""
    iv = mp.iv
    u = b_val * s_val
    if abs(float(u.mid)) < 0.1:
        ic = iv.mpf(0)
        is_ = iv.mpf(0)
        u2 = u * u
        tc = iv.mpf(1)
        ts = u
        for m in range(16):
            ic += tc / (p + 2 * m + 1)
            is_ += ts / (p + 2 * m + 2)
            tc *= -u2 / ((2 * m + 1) * (2 * m + 2))
            ts *= -u2 / ((2 * m + 2) * (2 * m + 3))
        # Exact remainder bound: |u|^32 / 32! < 0.1^32 / 2.6e35 < 1e-67 << 1e-35
        rem = iv.mpf(["-1e-35", "1e-35"])
        return (s_val ** (p + 1)) * (ic + rem), (s_val ** (p + 1)) * (is_ + rem)
    cu = iv.cos(u)
    su = iv.sin(u)
    ib = iv.mpf(1) / b_val
    cp = su * ib
    sp = (1 - cu) * ib
    for k in range(1, p + 1):
        sk = s_val ** k
        cp, sp = sk * su * ib - (k * ib) * sp, -sk * cu * ib + (k * ib) * cp
    return cp, sp


def _build_pbase_chunk(args):
    t_str, n_range = args
    mp.iv.dps = 30
    iv = mp.iv
    sig = iv.mpf(t_str) / 2
    s2 = iv.sqrt(2)
    pi = iv.pi
    out = []
    for n in n_range:
        kn = n * pi / sig
        fac = (iv.mpf(1) if n == 0 else iv.mpf(2)) / sig

        def cp(a, p, is_sin):
            if is_sin:
                _, s1 = iv_ic_is(p, a + kn, sig)
                _, s2_ = iv_ic_is(p, a - kn, sig)
                return fac * (s1 + s2_) / 2
            c1, _ = iv_ic_is(p, a + kn, sig)
            c2, _ = iv_ic_is(p, a - kn, sig)
            return fac * (c1 + c2) / 2

        row = (
            cp(iv.mpf(1), 0, False),
            -cp(iv.mpf(1), 1, True),
            -cp(iv.mpf(1), 2, False),
            cp(iv.mpf(1), 3, True),
            cp(s2, 0, False),
            -cp(s2, 1, True),
            -cp(s2, 2, False),
            cp(s2, 3, True),
        )
        out.append((n, [x._mpi_ for x in row]))
    return out


def _build_pmat_chunk(args):
    t_str, alphas, n_range = args
    mp.iv.dps = 30
    iv = mp.iv
    sig = iv.mpf(t_str) / 2
    pi = iv.pi
    a_iv = [iv.mpf(float(x)) for x in alphas]
    sin_as = [iv.sin(a * sig) for a in a_iv]
    a_sin = [a_iv[r] * sin_as[r] for r in range(len(alphas))]
    a2 = [a * a for a in a_iv]
    out = []
    for n in n_range:
        if n == 0:
            row = [sin_as[r] / (a_iv[r] * sig) for r in range(len(alphas))]
        else:
            kn2 = (n * pi / sig) ** 2
            fac = (iv.mpf(2) if n % 2 == 0 else iv.mpf(-2)) / sig
            row = [fac * a_sin[r] / (a2[r] - kn2) for r in range(len(alphas))]
        out.append((n, [(float(x.a), float(x.b)) for x in row]))
    return out


def verify_single_witness(wit, pure_iv: bool = False):
    """Verify one witness in outward-rounded mpmath.iv interval arithmetic."""
    ti = wit["tier"]
    th0_f = float(wit["th0"])
    lam_f = wit["lam"]
    wr_f = np.asarray(wit["w_re"], dtype=np.float64)
    wi_f = np.asarray(wit["w_im"], dtype=np.float64)
    al = G_TIERS[ti]["alphas"]
    n_ev = G_TIERS[ti]["N_eval"]
    r_cnt = len(al)

    mp.iv.dps = 35 if pure_iv else 30
    iv = mp.iv
    sig = iv.mpf(G_T_STR) / 2
    s2 = iv.sqrt(2)
    pi = iv.pi
    th0 = iv.mpf(th0_f)  # exact binary rational
    lam = [iv.mpf(float(x)) for x in lam_f]
    wr = [iv.mpf(float(x)) for x in wr_f]
    wi = [iv.mpf(float(x)) for x in wi_f]

    e1_r, e1_i = iv.cos(th0), iv.sin(th0)
    e2_r, e2_i = iv.cos(2 * th0), iv.sin(2 * th0)
    blam = lam[0] + lam[2] * e1_r + lam[3] * e1_i - lam[8] * e2_r - lam[9] * e2_i

    w_sum = iv.mpf(0)
    for r in range(r_cnt):
        w_sum += iv.sqrt(wr[r] * wr[r] + wi[r] * wi[r])

    a_iv = [iv.mpf(float(x)) for x in al]
    sin_as = [iv.sin(a * sig) for a in a_iv]
    a_sin = [a_iv[r] * sin_as[r] for r in range(r_cnt)]
    a2_iv = [a * a for a in a_iv]

    if r_cnt > 0 and not pure_iv:
        lo_m, hi_m = G_TIER_PMAT_IV_F[ti]
        pos_r = np.maximum(wr_f, 0.0)
        neg_r = np.minimum(wr_f, 0.0)
        pos_i = np.maximum(wi_f, 0.0)
        neg_i = np.minimum(wi_f, 0.0)
        # Rigorous IEEE-754 Higham inner-product error bound: gamma_R <= (R+4)*2^-52
        gam = (r_cnt + 4) * (2.0 ** -52)
        abs_m = np.maximum(np.abs(lo_m), np.abs(hi_m))
        err_r = gam * (abs_m @ np.abs(wr_f)) + 1e-300
        err_i = gam * (abs_m @ np.abs(wi_f)) + 1e-300
        pw_r_lo = (lo_m @ pos_r + hi_m @ neg_r) - err_r
        pw_r_hi = (hi_m @ pos_r + lo_m @ neg_r) + err_r
        pw_i_lo = (lo_m @ pos_i + hi_m @ neg_i) - err_i
        pw_i_hi = (hi_m @ pos_i + lo_m @ neg_i) + err_i

    c_sum = iv.mpf(0)
    for n in range(n_ev):
        p10, p11, p12, p13, p20, p21, p22, p23 = G_P_BASE_IV[n]
        cr = (
            (lam[0] if n == 0 else iv.mpf(0))
            + lam[2] * p10
            + lam[4] * p11
            + e1_r * (lam[6] * p12 + lam[7] * p13)
            + lam[8] * p20
            + lam[10] * p21
            - e2_r * (lam[12] * p22 + lam[13] * p23)
        )
        ci = (
            (lam[1] if n == 0 else iv.mpf(0))
            + lam[3] * p10
            + lam[5] * p11
            + e1_i * (lam[6] * p12 + lam[7] * p13)
            + lam[9] * p20
            + lam[11] * p21
            - e2_i * (lam[12] * p22 + lam[13] * p23)
        )
        if r_cnt > 0:
            if pure_iv:
                if n == 0:
                    for r in range(r_cnt):
                        pr = sin_as[r] / (a_iv[r] * sig)
                        cr -= pr * wr[r]
                        ci -= pr * wi[r]
                else:
                    kn2 = (n * pi / sig) ** 2
                    fac = (iv.mpf(2) if n % 2 == 0 else iv.mpf(-2)) / sig
                    for r in range(r_cnt):
                        pr = fac * a_sin[r] / (a2_iv[r] - kn2)
                        cr -= pr * wr[r]
                        ci -= pr * wi[r]
            else:
                cr -= iv.mpf([float(pw_r_lo[n]), float(pw_r_hi[n])])
                ci -= iv.mpf([float(pw_i_lo[n]), float(pw_i_hi[n])])
        c_sum += iv.sqrt(cr * cr + ci * ci)

    r1_r = (
        lam[2] * G_D1_1_IV[0]
        + lam[4] * G_D1_1_IV[1]
        + e1_r * (lam[6] * G_D1_1_IV[2] + lam[7] * G_D1_1_IV[3])
        + lam[8] * G_D1_2_IV[0]
        + lam[10] * G_D1_2_IV[1]
        - e2_r * (lam[12] * G_D1_2_IV[2] + lam[13] * G_D1_2_IV[3])
        + sum((wr[r] * a_sin[r] for r in range(r_cnt)), iv.mpf(0))
    )
    r1_i = (
        lam[3] * G_D1_1_IV[0]
        + lam[5] * G_D1_1_IV[1]
        + e1_i * (lam[6] * G_D1_1_IV[2] + lam[7] * G_D1_1_IV[3])
        + lam[9] * G_D1_2_IV[0]
        + lam[11] * G_D1_2_IV[1]
        - e2_i * (lam[12] * G_D1_2_IV[2] + lam[13] * G_D1_2_IV[3])
        + sum((wi[r] * a_sin[r] for r in range(r_cnt)), iv.mpf(0))
    )
    t1 = 2 * sig * iv.sqrt(r1_r * r1_r + r1_i * r1_i) / (pi * pi * (n_ev - 1))

    def tub_iv(a, c0, c1, c2, c3):
        return (
            c0 * (a ** 3 * G_LS_IV[0])
            + c1 * (3 * a ** 2 * G_LS_IV[0] + a ** 3 * G_LS_IV[1])
            + c2 * (6 * a * G_LS_IV[0] + 6 * a ** 2 * G_LS_IV[1] + a ** 3 * G_LS_IV[2])
            + c3 * (6 * G_LS_IV[0] + 18 * a * G_LS_IV[1] + 9 * a ** 2 * G_LS_IV[2] + a ** 3 * G_LS_IV[3])
        )

    l23 = iv.sqrt(lam[2] ** 2 + lam[3] ** 2)
    l45 = iv.sqrt(lam[4] ** 2 + lam[5] ** 2)
    l89 = iv.sqrt(lam[8] ** 2 + lam[9] ** 2)
    l1011 = iv.sqrt(lam[10] ** 2 + lam[11] ** 2)
    f3_iv = tub_iv(iv.mpf(1), l23, l45, abs(lam[6]), abs(lam[7])) + tub_iv(s2, l89, l1011, abs(lam[12]), abs(lam[13]))
    s3_sqrt = f3_iv + sum((iv.sqrt(wr[r] ** 2 + wi[r] ** 2) * (a_iv[r] ** 3) for r in range(r_cnt)), iv.mpf(0)) * iv.sqrt(sig)
    t3 = iv.sqrt(2 / sig) * ((sig / pi) ** 3) * s3_sqrt / iv.sqrt(5 * (n_ev - 1) ** 5)

    tv_iv = w_sum + c_sum + t1 + t3
    tv_width = float(tv_iv.b - tv_iv.a)

    if G_MODE == "tol":
        eps_s = iv.mpf("1e-5")
        eps_d = iv.mpf("1e-8")
        l89_tan = abs(lam[8] * e2_i - lam[9] * e2_r)
        td0 = (
            eps_s * eps_s / 2 * l23
            + eps_d * l45
            + abs(lam[6]) * ((eps_s + eps_s * eps_s / 2) * sig ** 2 + eps_d ** 2)
            + abs(lam[7]) * ((eps_s + eps_s * eps_s / 2) * sig ** 3 + 3 * s2 * eps_d * sig ** 2)
            + eps_s * eps_s / 2 * l89
            + eps_s * l89_tan
            + s2 * eps_d * l1011
            + abs(lam[12]) * ((eps_s + 2 * eps_d) * sig ** 2 + 2 * eps_d ** 2)
            + abs(lam[13]) * ((eps_s + 2 * eps_d) * sig ** 3 + 6 * eps_d * sig ** 2)
        )
        extra_lin = 2 * l89 * eps_s
    else:
        td0 = iv.mpf(0)
        extra_lin = iv.mpf(0)

    d1 = abs(-lam[2] * e1_i + lam[3] * e1_r + 2 * (lam[8] * e2_i - lam[9] * e2_r))
    a_lin = d1 + extra_lin + sig ** 2 * (abs(lam[6]) + 2 * abs(lam[12])) + sig ** 3 * (abs(lam[7]) + 2 * abs(lam[13]))
    a_quad = (l23 + 4 * l89) / 2

    margin_iv = blam - td0 - tv_iv
    lb_lo = float(((blam - td0) / tv_iv).a)
    cert_lo = float((blam / tv_iv).a)
    if float(margin_iv.a) <= 0.0:
        raise AssertionError(f"Interval margin <= 0 at th0={th0_f / math.pi:.7f}*pi: {margin_iv}")

    m_lo = float(margin_iv.a)
    al_hi = float(a_lin.b)
    aq_hi = float(a_quad.b)
    d_cert = 0.999 * ((-al_hi + math.sqrt(al_hi * al_hi + 4.0 * aq_hi * m_lo)) / (2.0 * aq_hi))
    d_iv = iv.mpf(float(d_cert))
    rem_iv = margin_iv - a_lin * d_iv - a_quad * d_iv * d_iv
    if float(rem_iv.a) <= 0.0:
        raise AssertionError(f"Interval quadratic check failed at th0={th0_f / math.pi:.7f}*pi")

    l_cons = float((th0 - d_iv).b)
    r_cons = float((th0 + d_iv).a)
    return (ti, th0_f, l_cons, r_cons, lb_lo, cert_lo, tv_width)


def main():
    global G_T_STR, G_MODE, G_TIERS, G_P_BASE_IV, G_D1_1_IV, G_D1_2_IV, G_LS_IV, G_TIER_PMAT_IV_F

    parser = argparse.ArgumentParser()
    parser.add_argument("cert_json", type=Path)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--pure-check-worst", action="store_true", help="Re-verify worst witness in pure zero-float64 35-digit mpmath.iv")
    args = parser.parse_args()

    t0 = time.monotonic()
    data = json.loads(args.cert_json.read_text())
    G_T_STR = data["T_str"]
    G_MODE = data["mode"]
    G_TIERS = data["tiers"]
    witnesses = data["witnesses"]
    n_max = max(t["N_eval"] for t in G_TIERS)

    mp.iv.dps = 30
    iv = mp.iv
    sig = iv.mpf(G_T_STR) / 2
    s2 = iv.sqrt(2)

    with Pool(args.workers) as pool:
        parts = pool.map(_build_pbase_chunk, [(G_T_STR, range(i, n_max, args.workers)) for i in range(args.workers)])
    G_P_BASE_IV = [None] * n_max
    for part in parts:
        for n, row in part:
            G_P_BASE_IV[n] = tuple(iv.make_mpf(m) for m in row)

    def iv_d1(a, w):
        c, s = iv.cos(a * w), iv.sin(a * w)
        return (-a * s, -s - a * w * c, -2 * w * c + a * w * w * s, 3 * w * w * s + a * w * w * w * c)

    G_D1_1_IV = iv_d1(iv.mpf(1), sig)
    G_D1_2_IV = iv_d1(s2, sig)
    G_LS_IV = [iv.sqrt((sig ** (2 * p + 1)) / (2 * p + 1)) for p in range(4)]

    G_TIER_PMAT_IV_F = []
    for ti, tier in enumerate(G_TIERS):
        al = tier["alphas"]
        n_ev = tier["N_eval"]
        if len(al) == 0:
            G_TIER_PMAT_IV_F.append((None, None))
            continue
        with Pool(args.workers) as pool:
            parts = pool.map(_build_pmat_chunk, [(G_T_STR, al, range(i, n_ev, args.workers)) for i in range(args.workers)])
        lo_arr = np.empty((n_ev, len(al)), dtype=np.float64)
        hi_arr = np.empty((n_ev, len(al)), dtype=np.float64)
        for part in parts:
            for n, row in part:
                for r, (la, hb) in enumerate(row):
                    lo_arr[n, r] = math.nextafter(math.nextafter(la, -math.inf), -math.inf)
                    hi_arr[n, r] = math.nextafter(math.nextafter(hb, math.inf), math.inf)
        G_TIER_PMAT_IV_F.append((lo_arr, hi_arr))

    t_ver = time.monotonic()
    with Pool(args.workers) as pool:
        results = pool.map(verify_single_witness, witnesses)
    results.sort(key=lambda x: x[1])
    t_end = time.monotonic()

    l_cov = results[0][2]
    r_cov = results[0][3]
    max_gap = -1e9
    for rec in results[1:]:
        gap = rec[2] - r_cov
        if gap > max_gap:
            max_gap = gap
        if rec[3] > r_cov:
            r_cov = rec[3]

    min_lb = min(results, key=lambda x: x[4])
    min_cert = min(results, key=lambda x: x[5])
    max_w = max(x[6] for x in results)
    pi_hi = float(iv.pi.b)
    tier_cnts = [sum(1 for r in results if r[0] == ti) for ti in range(len(G_TIERS))]

    print("=" * 72)
    print(f"VERIFIED CERTIFICATE: {args.cert_json.name} (T = {G_T_STR}, mode = {G_MODE})")
    print(f"  Witnesses        : {len(results)} (tiers = {tier_cnts})")
    print(f"  Covered interval : [{l_cov / math.pi:+.8f}*pi, {r_cov / math.pi:+.8f}*pi]")
    print(f"  Covers 0?        : {l_cov < 0.0} (L_0 = {l_cov:+.3e} rad)")
    print(f"  Covers pi?       : {r_cov > pi_hi} (R_last - pi_hi = {r_cov - pi_hi:+.3e} rad)")
    print(f"  Max adjacent gap : {max_gap:+.3e} rad (ZERO GAPS: {max_gap < 0.0})")
    print(f"  Max TV iv width  : {max_w:.3e}")
    print(f"  Min IV LB ({G_MODE:5s}) : {min_lb[4]:.9f} > 1.0 (at th0 = {min_lb[1] / math.pi:.7f}*pi, tier {min_lb[0]})")
    print(f"  Min IV CERT_LB   : {min_cert[5]:.9f} > 1.0 (at th0 = {min_cert[1] / math.pi:.7f}*pi, tier {min_cert[0]})")
    print(f"  Elapsed          : {t_end - t0:.1f}s total ({t_end - t_ver:.1f}s witness verification)")
    print("=" * 72)

    assert l_cov < 0.0 and r_cov > pi_hi and max_gap < 0.0 and min_lb[4] > 1.0

    if args.pure_check_worst:
        worst_idx = min(range(len(witnesses)), key=lambda idx: abs(witnesses[idx]["th0"] - min_lb[1]))
        t_p = time.monotonic()
        pure_res = verify_single_witness(witnesses[worst_idx], pure_iv=True)
        print(
            f"PURE 35-digit zero-float64 check on worst witness (th0={pure_res[1]/math.pi:.7f}*pi): "
            f"LB={pure_res[4]:.9f}, CERT={pure_res[5]:.9f}, tv_width={pure_res[6]:.3e} ({time.monotonic()-t_p:.1f}s)"
        )
        assert pure_res[4] > 1.0


if __name__ == "__main__":
    main()
