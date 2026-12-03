#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using cd = std::complex<double>;

struct Mat2 {
    cd a00, a01, a10, a11;
};

inline Mat2 mul2(const Mat2& A, const Mat2& B) {
    return {
        A.a00 * B.a00 + A.a01 * B.a10,
        A.a00 * B.a01 + A.a01 * B.a11,
        A.a10 * B.a00 + A.a11 * B.a10,
        A.a10 * B.a01 + A.a11 * B.a11
    };
}

inline Mat2 add2(const Mat2& A, const Mat2& B) {
    return {A.a00 + B.a00, A.a01 + B.a01, A.a10 + B.a10, A.a11 + B.a11};
}

struct Vec4 {
    cd p0, p1, d0, d1;
};

struct EvalResult {
    std::array<double, 14> r;
    double norm2;
    double state_err2;
    double deriv_norm;
    double infidelity;
};

struct SystemTrace {
    Vec4 final_v;
    std::vector<Vec4> dv_dphi;
    std::vector<Vec4> dv_ddt;
};

void eval_system(const std::vector<double>& phi, const std::vector<double>& dt,
                 double alpha, bool need_jac, SystemTrace& out) {
    const int M = (int)phi.size();
    std::vector<Vec4> states(M + 1);
    states[0] = {cd(1.0, 0.0), cd(0.0, 0.0), cd(0.0, 0.0), cd(0.0, 0.0)};

    std::vector<double> c_arr(M), s_arr(M), th_arr(M);
    std::vector<cd> ep_arr(M);

    for (int k = 0; k < M; ++k) {
        double th = 0.5 * alpha * dt[k];
        double c = std::cos(th);
        double s = std::sin(th);
        cd ep(std::cos(phi[k]), std::sin(phi[k]));
        c_arr[k] = c; s_arr[k] = s; th_arr[k] = th; ep_arr[k] = ep;

        cd g01 = cd(0.0, -1.0) * ep * s;
        cd g10 = cd(0.0, -1.0) * std::conj(ep) * s;
        double gp00 = -th * s;
        cd gp01 = cd(0.0, -1.0) * ep * (th * c);
        cd gp10 = cd(0.0, -1.0) * std::conj(ep) * (th * c);

        const Vec4& v = states[k];
        Vec4& vn = states[k + 1];
        vn.p0 = c * v.p0 + g01 * v.p1;
        vn.p1 = g10 * v.p0 + c * v.p1;
        vn.d0 = c * v.d0 + g01 * v.d1 + gp00 * v.p0 + gp01 * v.p1;
        vn.d1 = g10 * v.d0 + c * v.d1 + gp10 * v.p0 + gp00 * v.p1;
    }
    out.final_v = states[M];
    if (!need_jac) return;

    out.dv_dphi.resize(M);
    out.dv_ddt.resize(M);

    Mat2 P = {cd(1, 0), cd(0, 0), cd(0, 0), cd(1, 0)};
    Mat2 Q = {cd(0, 0), cd(0, 0), cd(0, 0), cd(0, 0)};

    for (int k = M - 1; k >= 0; --k) {
        double c = c_arr[k], s = s_arr[k], th = th_arr[k];
        cd ep = ep_arr[k], epc = std::conj(ep);
        const Vec4& v = states[k];

        {
            cd dg01 = ep * s, dg10 = -epc * s;
            cd dgp01 = ep * (th * c), dgp10 = -epc * (th * c);
            cd dp0 = dg01 * v.p1, dp1 = dg10 * v.p0;
            cd dd0 = dg01 * v.d1 + dgp01 * v.p1;
            cd dd1 = dg10 * v.d0 + dgp10 * v.p0;
            out.dv_dphi[k] = {
                P.a00 * dp0 + P.a01 * dp1,
                P.a10 * dp0 + P.a11 * dp1,
                Q.a00 * dp0 + Q.a01 * dp1 + P.a00 * dd0 + P.a01 * dd1,
                Q.a10 * dp0 + Q.a11 * dp1 + P.a10 * dd0 + P.a11 * dd1
            };
        }
        {
            double fac = 0.5 * alpha;
            double dg00 = -s;
            cd dg01 = cd(0, -1) * ep * c, dg10 = cd(0, -1) * epc * c;
            double dgp00 = -s - th * c, a_off = c - th * s;
            cd dgp01 = cd(0, -1) * ep * a_off, dgp10 = cd(0, -1) * epc * a_off;
            cd dp0 = fac * (dg00 * v.p0 + dg01 * v.p1);
            cd dp1 = fac * (dg10 * v.p0 + dg00 * v.p1);
            cd dd0 = fac * (dg00 * v.d0 + dg01 * v.d1 + dgp00 * v.p0 + dgp01 * v.p1);
            cd dd1 = fac * (dg10 * v.d0 + dg00 * v.d1 + dgp10 * v.p0 + dgp00 * v.p1);
            out.dv_ddt[k] = {
                P.a00 * dp0 + P.a01 * dp1,
                P.a10 * dp0 + P.a11 * dp1,
                Q.a00 * dp0 + Q.a01 * dp1 + P.a00 * dd0 + P.a01 * dd1,
                Q.a10 * dp0 + Q.a11 * dp1 + P.a10 * dd0 + P.a11 * dd1
            };
        }

        Mat2 G = {cd(c, 0), cd(0, -1) * ep * s, cd(0, -1) * epc * s, cd(c, 0)};
        Mat2 Gp = {cd(-th * s, 0), cd(0, -1) * ep * (th * c), cd(0, -1) * epc * (th * c), cd(-th * s, 0)};
        Q = add2(mul2(Q, G), mul2(P, Gp));
        P = mul2(P, G);
    }
}

EvalResult eval_all(const std::vector<double>& phi, const std::vector<double>& dt,
                    bool need_jac,
                    std::vector<double>* Jphi = nullptr,
                    std::vector<double>* Jdt = nullptr) {
    static const double SQRT2 = std::sqrt(2.0);
    SystemTrace t1, t2;
    eval_system(phi, dt, 1.0, need_jac, t1);
    eval_system(phi, dt, SQRT2, need_jac, t2);

    const Vec4& v1 = t1.final_v;
    const Vec4& v2 = t2.final_v;
    cd cz = v2.p0 + v1.p0 * v1.p0;

    EvalResult res;
    res.r = {
        v1.p1.real(), v1.p1.imag(),
        v2.p1.real(), v2.p1.imag(),
        cz.real(),    cz.imag(),
        v1.d0.real(), v1.d0.imag(),
        v1.d1.real(), v1.d1.imag(),
        v2.d0.real(), v2.d0.imag(),
        v2.d1.real(), v2.d1.imag()
    };
    double n2 = 0.0;
    for (double x : res.r) n2 += x * x;
    res.norm2 = n2;

    double a_abs = std::abs(v1.p0);
    cd z = (a_abs > 1e-15) ? (v1.p0 / a_abs) : cd(1, 0);
    cd z2 = z * z;
    double single_err2 = std::norm(v1.p0 - z) + std::norm(v1.p1);
    double pair_err2 = std::norm(v2.p0 + z2) + std::norm(v2.p1);
    res.state_err2 = std::max(single_err2, pair_err2);
    double d1_err2 = std::norm(v1.d0) + std::norm(v1.d1);
    double d2_err2 = 0.25 * (std::norm(v2.d0) + std::norm(v2.d1) + std::norm(v2.p1));
    res.deriv_norm = std::sqrt(std::max(d1_err2, d2_err2));
    cd ov = cd(1, 0) + 2.0 * std::conj(z) * v1.p0 - std::conj(z2) * v2.p0;
    res.infidelity = std::max(0.0, 1.0 - std::norm(ov) / 16.0);

    if (need_jac) {
        const int M = (int)phi.size();
        if (Jphi) {
            Jphi->resize(14 * M);
            for (int k = 0; k < M; ++k) {
                const Vec4& g1 = t1.dv_dphi[k];
                const Vec4& g2 = t2.dv_dphi[k];
                cd dcz = g2.p0 + 2.0 * v1.p0 * g1.p0;
                double col[14] = {
                    g1.p1.real(), g1.p1.imag(), g2.p1.real(), g2.p1.imag(),
                    dcz.real(), dcz.imag(), g1.d0.real(), g1.d0.imag(),
                    g1.d1.real(), g1.d1.imag(), g2.d0.real(), g2.d0.imag(),
                    g2.d1.real(), g2.d1.imag()
                };
                for (int i = 0; i < 14; ++i) (*Jphi)[i * M + k] = col[i];
            }
        }
        if (Jdt) {
            Jdt->resize(14 * M);
            for (int k = 0; k < M; ++k) {
                const Vec4& g1 = t1.dv_ddt[k];
                const Vec4& g2 = t2.dv_ddt[k];
                cd dcz = g2.p0 + 2.0 * v1.p0 * g1.p0;
                double col[14] = {
                    g1.p1.real(), g1.p1.imag(), g2.p1.real(), g2.p1.imag(),
                    dcz.real(), dcz.imag(), g1.d0.real(), g1.d0.imag(),
                    g1.d1.real(), g1.d1.imag(), g2.d0.real(), g2.d0.imag(),
                    g2.d1.real(), g2.d1.imag()
                };
                for (int i = 0; i < 14; ++i) (*Jdt)[i * M + k] = col[i];
            }
        }
    }
    return res;
}

bool solve14(double A[14][14], const double b[14], double x[14]) {
    double M[14][15];
    for (int i = 0; i < 14; ++i) {
        for (int j = 0; j < 14; ++j) M[i][j] = A[i][j];
        M[i][14] = b[i];
    }
    for (int col = 0; col < 14; ++col) {
        int piv = col;
        double best = std::abs(M[col][col]);
        for (int row = col + 1; row < 14; ++row) {
            if (std::abs(M[row][col]) > best) { best = std::abs(M[row][col]); piv = row; }
        }
        if (best < 1e-30) return false;
        if (piv != col) for (int j = col; j <= 14; ++j) std::swap(M[col][j], M[piv][j]);
        double inv = 1.0 / M[col][col];
        for (int row = col + 1; row < 14; ++row) {
            double f = M[row][col] * inv;
            for (int j = col + 1; j <= 14; ++j) M[row][j] -= f * M[col][j];
        }
    }
    for (int i = 13; i >= 0; --i) {
        double s = M[i][14];
        for (int j = i + 1; j < 14; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

// Joint variable-dt + phi LM with sum(dt) = T fixed, parameterized by dt_k = T * exp(u_k) / sum(exp(u_j))
// Or if optimize_dt == false, equal dt_k = T/M.
double lm_solve(std::vector<double>& phi, std::vector<double>& u_dt, double T,
                bool optimize_dt, int max_iter, double tol_norm2 = 1e-26) {
    const int M = (int)phi.size();
    auto make_dt = [&](const std::vector<double>& u) {
        std::vector<double> dt(M);
        if (!optimize_dt) {
            std::fill(dt.begin(), dt.end(), T / M);
            return dt;
        }
        double mx = *std::max_element(u.begin(), u.end());
        double s = 0.0;
        for (int k = 0; k < M; ++k) { dt[k] = std::exp(u[k] - mx); s += dt[k]; }
        for (int k = 0; k < M; ++k) dt[k] = T * dt[k] / s;
        return dt;
    };

    std::vector<double> dt = make_dt(u_dt);
    std::vector<double> Jphi, Jdt;
    EvalResult cur = eval_all(phi, dt, true, &Jphi, optimize_dt ? &Jdt : nullptr);
    double lam = 1e-3;
    const int Nvar = optimize_dt ? (2 * M) : M;
    std::vector<double> Jfull(14 * Nvar);

    auto build_Jfull = [&]() {
        for (int i = 0; i < 14; ++i) {
            for (int k = 0; k < M; ++k) Jfull[i * Nvar + k] = Jphi[i * M + k];
            if (optimize_dt) {
                // d(dt_j)/d(u_k) = dt_k * (delta_{jk} - dt_j / T)
                // => dF_i/du_k = dt_k * (Jdt[i,k] - (1/T) * sum_j Jdt[i,j]*dt_j)
                double avg = 0.0;
                for (int j = 0; j < M; ++j) avg += Jdt[i * M + j] * dt[j];
                avg /= T;
                for (int k = 0; k < M; ++k) Jfull[i * Nvar + M + k] = dt[k] * (Jdt[i * M + k] - avg);
            }
        }
    };
    build_Jfull();

    for (int it = 0; it < max_iter; ++it) {
        if (cur.norm2 < tol_norm2) break;
        double G[14][14];
        for (int i = 0; i < 14; ++i) {
            for (int j = i; j < 14; ++j) {
                double s = 0.0;
                const double* Ji = &Jfull[i * Nvar];
                const double* Jj = &Jfull[j * Nvar];
                for (int k = 0; k < Nvar; ++k) s += Ji[k] * Jj[k];
                G[i][j] = G[j][i] = s;
            }
        }
        bool accepted = false;
        for (int trial = 0; trial < 12; ++trial) {
            double A[14][14];
            for (int i = 0; i < 14; ++i) {
                for (int j = 0; j < 14; ++j) A[i][j] = G[i][j];
                A[i][i] += lam;
            }
            double y[14];
            if (!solve14(A, cur.r.data(), y)) { lam *= 10.0; continue; }
            std::vector<double> phi_new = phi, u_new = u_dt;
            double max_du = 0.0;
            for (int k = 0; k < M; ++k) {
                double sp = 0.0;
                for (int i = 0; i < 14; ++i) sp += Jfull[i * Nvar + k] * y[i];
                phi_new[k] -= sp;
                if (optimize_dt) {
                    double su = 0.0;
                    for (int i = 0; i < 14; ++i) su += Jfull[i * Nvar + M + k] * y[i];
                    u_new[k] -= su;
                    max_du = std::max(max_du, std::abs(su));
                }
            }
            if (optimize_dt && max_du > 2.0) { lam *= 5.0; continue; }
            if (optimize_dt) {
                double mean_u = 0.0;
                for (double v : u_new) mean_u += v;
                mean_u /= M;
                for (double& v : u_new) v = std::clamp(v - mean_u, -8.0, 8.0);
            }
            auto dt_new = make_dt(u_new);
            EvalResult nxt = eval_all(phi_new, dt_new, false);
            if (nxt.norm2 < cur.norm2) {
                phi.swap(phi_new);
                u_dt.swap(u_new);
                dt.swap(dt_new);
                cur = eval_all(phi, dt, true, &Jphi, optimize_dt ? &Jdt : nullptr);
                build_Jfull();
                lam = std::max(1e-14, lam * 0.3);
                accepted = true;
                break;
            } else {
                lam = std::min(1e9, lam * 5.0);
            }
        }
        if (!accepted) break;
    }
    return cur.norm2;
}

double continue_down(std::vector<double>& phi, std::vector<double>& u_dt, double& T,
                     bool optimize_dt, double min_T, double init_step = 0.05, double min_step = 1e-6) {
    const int M = (int)phi.size();
    double step = init_step;
    double n2 = lm_solve(phi, u_dt, T, optimize_dt, 100, 1e-26);
    if (n2 > 1e-22) return n2;

    while (T > min_T && step >= min_step) {
        double T_try = std::max(min_T, T - step);
        std::vector<double> phi_try = phi, u_try = u_dt;
        // Tangent predictor for equal dt (or plain warm start for var dt)
        if (!optimize_dt) {
            std::vector<double> dt(M, T / M);
            std::vector<double> Jphi, Jdt;
            eval_all(phi, dt, true, &Jphi, &Jdt);
            double JT[14] = {0};
            for (int i = 0; i < 14; ++i) {
                double s = 0.0;
                for (int k = 0; k < M; ++k) s += Jdt[i * M + k];
                JT[i] = s / M;
            }
            double G[14][14];
            for (int i = 0; i < 14; ++i) {
                for (int j = i; j < 14; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < M; ++k) s += Jphi[i * M + k] * Jphi[j * M + k];
                    G[i][j] = G[j][i] = s;
                }
                G[i][i] += 1e-8;
            }
            double rhs[14], y[14];
            for (int i = 0; i < 14; ++i) rhs[i] = JT[i] * (T_try - T);
            if (solve14(G, rhs, y)) {
                for (int k = 0; k < M; ++k) {
                    double dpk = 0.0;
                    for (int i = 0; i < 14; ++i) dpk += Jphi[i * M + k] * y[i];
                    phi_try[k] -= dpk;
                }
            }
        }
        double n2_try = lm_solve(phi_try, u_try, T_try, optimize_dt, 80, 1e-26);
        if (n2_try < 1e-22) {
            phi.swap(phi_try); u_dt.swap(u_try); T = T_try; n2 = n2_try;
            step = std::min(0.2, step * 1.25);
        } else {
            std::vector<double> phi_try2 = phi, u_try2 = u_dt;
            double n2_try2 = lm_solve(phi_try2, u_try2, T_try, optimize_dt, 80, 1e-26);
            if (n2_try2 < 1e-22) {
                phi.swap(phi_try2); u_dt.swap(u_try2); T = T_try; n2 = n2_try2;
                step = std::min(0.2, step * 1.15);
            } else {
                step *= 0.5;
            }
        }
    }
    return n2;
}

void save_pulse_vardt(const std::string& path, double T, const std::vector<double>& phi,
                      const std::vector<double>& dt) {
    std::ofstream f(path);
    f << std::setprecision(17) << T << " " << phi.size() << "\n";
    for (size_t k = 0; k < phi.size(); ++k) f << dt[k] << " " << phi[k] << "\n";
}

void init_diverse(std::mt19937_64& rng, int s, int M, double T, std::vector<double>& phi) {
    std::uniform_real_distribution<double> u_ang(-M_PI, M_PI);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    phi.assign(M, 0.0);
    int fam = s % 8;
    if (fam == 0) {
        // Linear detuning + Fourier
        double det = (u01(rng) * 2.0 - 1.0) * 5.0;
        int K = 2 + (s / 8) % 8;
        for (int k = 0; k < M; ++k) {
            double t = T * (k + 0.5) / M;
            phi[k] = det * t;
        }
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng) * 2.0 / m, b = norm(rng) * 2.0 / m;
            for (int k = 0; k < M; ++k) {
                double x = 2.0 * M_PI * (k + 0.5) / M;
                phi[k] += a * std::cos(m * x) + b * std::sin(m * x);
            }
        }
    } else if (fam == 1) {
        // Piecewise constant random jumps (5..20 blocks)
        int B = 5 + (s / 8) % 16;
        std::vector<double> vals(B);
        for (int b = 0; b < B; ++b) vals[b] = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = vals[(k * B) / M];
    } else if (fam == 2) {
        // Chirped + symmetric/antisymmetric
        double c1 = norm(rng) * 2.0, c2 = norm(rng) * 1.5;
        int K = 2 + (s / 8) % 6;
        for (int k = 0; k < M; ++k) {
            double x = 2.0 * (k + 0.5) / M - 1.0; // [-1, 1]
            phi[k] = c1 * x + c2 * x * x;
        }
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng) * 2.5 / m;
            for (int k = 0; k < M; ++k) {
                double x = M_PI * (k + 0.5) / M;
                phi[k] += a * ((s & 8) ? std::cos(m * x) : std::sin(m * x));
            }
        }
    } else if (fam == 3) {
        // Large-amplitude multi-frequency modulation
        int nwaves = 1 + (s / 8) % 4;
        for (int w = 0; w < nwaves; ++w) {
            double A = (0.5 + 5.0 * u01(rng));
            double om = (0.3 + 4.0 * u01(rng));
            double ph0 = u_ang(rng);
            for (int k = 0; k < M; ++k) {
                double t = T * (k + 0.5) / M;
                phi[k] += A * std::sin(om * t + ph0);
            }
        }
    } else if (fam == 4) {
        // Discrete bang-bang pi or pi/2 jumps (composite pulse seed)
        int B = 6 + (s / 8) % 15;
        int nlevels = (s & 8) ? 2 : 4;
        std::vector<double> vals(B);
        for (int b = 0; b < B; ++b) {
            vals[b] = (2.0 * M_PI / nlevels) * (rng() % nlevels) + norm(rng) * 0.2;
        }
        for (int k = 0; k < M; ++k) phi[k] = vals[(k * B) / M];
    } else if (fam == 5) {
        // Pure iid uniform random
        for (int k = 0; k < M; ++k) phi[k] = u_ang(rng);
    } else if (fam == 6) {
        // Time-symmetric or time-antisymmetric random blocks + smooth
        int half = (M + 1) / 2;
        bool anti = (s & 8) != 0;
        double shift = u_ang(rng);
        int K = 2 + (s / 16) % 6;
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng) * 3.0 / m, b = norm(rng) * 3.0 / m;
            for (int k = 0; k < half; ++k) {
                double x = 2.0 * M_PI * (k + 0.5) / half;
                phi[k] += a * std::cos(m * x) + b * std::sin(m * x);
            }
        }
        for (int k = 0; k < M; ++k) {
            int r = M - 1 - k;
            if (k >= half) phi[k] = anti ? (-phi[r] + shift) : (phi[r] + shift);
        }
    } else {
        // Two-lobe or three-lobe composite with phase offsets
        int lobes = 2 + ((s / 8) % 2);
        int L = M / lobes;
        std::vector<double> base(L, 0.0);
        int K = 2 + (s / 16) % 5;
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng) * 2.5 / m, b = norm(rng) * 2.5 / m;
            for (int k = 0; k < L; ++k) {
                double x = 2.0 * M_PI * (k + 0.5) / L;
                base[k] += a * std::cos(m * x) + b * std::sin(m * x);
            }
        }
        std::vector<double> offs(lobes);
        for (int l = 0; l < lobes; ++l) offs[l] = u_ang(rng);
        for (int k = 0; k < M; ++k) {
            int l = std::min(lobes - 1, k / L);
            phi[k] = base[k % L] + offs[l] + norm(rng) * 0.05;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "--refine") {
        // --refine <in_txt> <M_new> <out_vardt_txt> [opt_dt 0/1]
        std::ifstream fin(argv[2]);
        double T; int M_old;
        fin >> T >> M_old;
        std::vector<double> phi_old(M_old);
        for (int k = 0; k < M_old; ++k) fin >> phi_old[k];
        // Unwrap
        std::vector<double> u(M_old);
        u[0] = phi_old[0];
        for (int k = 1; k < M_old; ++k) {
            double d = std::fmod(phi_old[k] - phi_old[k - 1] + 3 * M_PI, 2 * M_PI) - M_PI;
            u[k] = u[k - 1] + d;
        }
        int M_new = std::atoi(argv[3]);
        std::string out_file = argv[4];
        bool opt_dt = (argc > 5 && std::atoi(argv[5]) != 0);

        std::vector<double> phi(M_new);
        for (int k = 0; k < M_new; ++k) {
            double pos = (k + 0.5) * M_old / M_new - 0.5;
            int i0 = std::clamp((int)std::floor(pos), 0, M_old - 1);
            int i1 = std::clamp(i0 + 1, 0, M_old - 1);
            double frac = std::clamp(pos - i0, 0.0, 1.0);
            phi[k] = (1.0 - frac) * u[i0] + frac * u[i1];
        }
        std::vector<double> u_dt(M_new, 0.0);
        double n2 = continue_down(phi, u_dt, T, opt_dt, 7.5, 0.02, 1e-7);
        std::vector<double> dt(M_new);
        if (!opt_dt) std::fill(dt.begin(), dt.end(), T / M_new);
        else {
            double mx = *std::max_element(u_dt.begin(), u_dt.end()), s = 0;
            for (int k = 0; k < M_new; ++k) { dt[k] = std::exp(u_dt[k] - mx); s += dt[k]; }
            for (int k = 0; k < M_new; ++k) dt[k] = T * dt[k] / s;
        }
        EvalResult ev = eval_all(phi, dt, false);
        std::printf("Refined M=%d (opt_dt=%d): T=%.10f norm2=%.2e state_err2=%.2e deriv=%.2e infid=%.2e\n",
                    M_new, (int)opt_dt, T, n2, ev.state_err2, ev.deriv_norm, ev.infidelity);
        save_pulse_vardt(out_file, T, phi, dt);
        return 0;
    }

    if (mode == "--fixedT") {
        // --fixedT <M> <T> <n_starts> <opt_dt 0/1> <out_file> <seed>
        int M = std::atoi(argv[2]);
        double T = std::atof(argv[3]);
        int n_starts = std::atoi(argv[4]);
        bool opt_dt = std::atoi(argv[5]) != 0;
        std::string out_file = argv[6];
        int seed_base = std::atoi(argv[7]);

        std::printf("Direct fixed-T search: M=%d, T=%.4f, starts=%d, opt_dt=%d, threads=%d\n",
                    M, T, n_starts, (int)opt_dt, omp_get_max_threads());
        std::fflush(stdout);

        double best_n2 = 1e9;
        double best_T_cont = 1e9;
        std::atomic<int> hits{0};
        std::mutex mtx;

        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < n_starts; ++s) {
            std::mt19937_64 rng(seed_base + s * 1000003ULL);
            std::vector<double> phi, u_dt(M, 0.0);
            init_diverse(rng, s, M, T, phi);
            if (opt_dt) {
                std::normal_distribution<double> nd(0.0, 0.5);
                for (int k = 0; k < M; ++k) u_dt[k] = nd(rng);
            }
            double n2 = lm_solve(phi, u_dt, T, opt_dt, 180, 1e-26);
            if (n2 < 1e-20) {
                hits++;
                double Tloc = T;
                continue_down(phi, u_dt, Tloc, opt_dt, 7.5, 0.05, 1e-5);
                std::lock_guard<std::mutex> lock(mtx);
                if (Tloc < best_T_cont) {
                    best_T_cont = Tloc;
                    std::vector<double> dt(M);
                    if (!opt_dt) std::fill(dt.begin(), dt.end(), Tloc / M);
                    else {
                        double mx = *std::max_element(u_dt.begin(), u_dt.end()), sm = 0;
                        for (int k = 0; k < M; ++k) { dt[k] = std::exp(u_dt[k] - mx); sm += dt[k]; }
                        for (int k = 0; k < M; ++k) dt[k] = Tloc * dt[k] / sm;
                    }
                    EvalResult ev = eval_all(phi, dt, false);
                    std::printf("  [HIT seed=%d fam=%d] T=%.8f | state_err2=%.2e deriv=%.2e infid=%.2e\n",
                                s, s % 8, Tloc, ev.state_err2, ev.deriv_norm, ev.infidelity);
                    std::fflush(stdout);
                    save_pulse_vardt(out_file, Tloc, phi, dt);
                }
            } else {
                std::lock_guard<std::mutex> lock(mtx);
                if (n2 < best_n2) best_n2 = n2;
            }
        }
        std::printf("Finished fixed-T=%.4f: hits=%d/%d, best_T=%.8f, best_nonhit_norm2=%.3e\n",
                    T, hits.load(), n_starts, best_T_cont, best_n2);
        return 0;
    }

    return 1;
}
