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

// Propagate a single coupling alpha, optionally filling d(p0,p1,d0,d1)/dphi_k and /ddt_k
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
        c_arr[k] = c;
        s_arr[k] = s;
        th_arr[k] = th;
        ep_arr[k] = ep;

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

        // d/dphi_k
        {
            cd dg01 = ep * s;
            cd dg10 = -epc * s;
            cd dgp01 = ep * (th * c);
            cd dgp10 = -epc * (th * c);
            cd dp0 = dg01 * v.p1;
            cd dp1 = dg10 * v.p0;
            cd dd0 = dg01 * v.d1 + dgp01 * v.p1;
            cd dd1 = dg10 * v.d0 + dgp10 * v.p0;
            out.dv_dphi[k] = {
                P.a00 * dp0 + P.a01 * dp1,
                P.a10 * dp0 + P.a11 * dp1,
                Q.a00 * dp0 + Q.a01 * dp1 + P.a00 * dd0 + P.a01 * dd1,
                Q.a10 * dp0 + Q.a11 * dp1 + P.a10 * dd0 + P.a11 * dd1
            };
        }

        // d/ddt_k = (alpha/2) * d/dth_k
        {
            double fac = 0.5 * alpha;
            double dg00 = -s;
            cd dg01 = cd(0, -1) * ep * c;
            cd dg10 = cd(0, -1) * epc * c;
            double dgp00 = -s - th * c;
            double a_off = c - th * s;
            cd dgp01 = cd(0, -1) * ep * a_off;
            cd dgp10 = cd(0, -1) * epc * a_off;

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

// Evaluate residuals and optional Jacobian wrt phi (14 x M) and wrt dt (14 x M)
// Residual vector (14 real entries):
// 0,1: p11 (re, im)
// 2,3: p21 (re, im)
// 4,5: p20 + p10^2 (re, im)
// 6,7: d10 (re, im)
// 8,9: d11 (re, im)
// 10,11: d20 (re, im)
// 12,13: d21 (re, im)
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

    // Exact checker metrics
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
                    g1.p1.real(), g1.p1.imag(),
                    g2.p1.real(), g2.p1.imag(),
                    dcz.real(),   dcz.imag(),
                    g1.d0.real(), g1.d0.imag(),
                    g1.d1.real(), g1.d1.imag(),
                    g2.d0.real(), g2.d0.imag(),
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
                    g1.p1.real(), g1.p1.imag(),
                    g2.p1.real(), g2.p1.imag(),
                    dcz.real(),   dcz.imag(),
                    g1.d0.real(), g1.d0.imag(),
                    g1.d1.real(), g1.d1.imag(),
                    g2.d0.real(), g2.d0.imag(),
                    g2.d1.real(), g2.d1.imag()
                };
                for (int i = 0; i < 14; ++i) (*Jdt)[i * M + k] = col[i];
            }
        }
    }
    return res;
}

// Solve 14x14 SPD linear system (A x = b) via Gaussian elimination with partial pivoting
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
            if (std::abs(M[row][col]) > best) {
                best = std::abs(M[row][col]);
                piv = row;
            }
        }
        if (best < 1e-30) return false;
        if (piv != col) {
            for (int j = col; j <= 14; ++j) std::swap(M[col][j], M[piv][j]);
        }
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

// Dual Levenberg-Marquardt for fixed equal-dt pulse (optimize phi)
// Returns final norm2.
double lm_solve_phi(std::vector<double>& phi, double T, int max_iter,
                    double tol_norm2 = 1e-26, double reg_smooth = 0.0) {
    const int M = (int)phi.size();
    std::vector<double> dt(M, T / M);
    std::vector<double> J;
    EvalResult cur = eval_all(phi, dt, true, &J, nullptr);
    double lam = 1e-3;

    for (int it = 0; it < max_iter; ++it) {
        if (cur.norm2 < tol_norm2) break;

        // Compute G = J * J^T (14 x 14)
        double G[14][14];
        for (int i = 0; i < 14; ++i) {
            for (int j = i; j < 14; ++j) {
                double s = 0.0;
                const double* Ji = &J[i * M];
                const double* Jj = &J[j * M];
                for (int k = 0; k < M; ++k) s += Ji[k] * Jj[k];
                G[i][j] = G[j][i] = s;
            }
        }

        // Try LM damping
        bool accepted = false;
        for (int trial = 0; trial < 12; ++trial) {
            double A[14][14];
            for (int i = 0; i < 14; ++i) {
                for (int j = 0; j < 14; ++j) A[i][j] = G[i][j];
                A[i][i] += lam;
            }
            double y[14];
            if (!solve14(A, cur.r.data(), y)) {
                lam *= 10.0;
                continue;
            }
            std::vector<double> phi_new = phi;
            for (int k = 0; k < M; ++k) {
                double step = 0.0;
                for (int i = 0; i < 14; ++i) step += J[i * M + k] * y[i];
                // optional tiny smoothing pull in nullspace (ignored when reg_smooth==0)
                phi_new[k] -= step;
            }
            (void)reg_smooth;
            EvalResult nxt = eval_all(phi_new, dt, false);
            if (nxt.norm2 < cur.norm2) {
                phi.swap(phi_new);
                cur = eval_all(phi, dt, true, &J, nullptr);
                lam = std::max(1e-14, lam * 0.3);
                accepted = true;
                break;
            } else {
                lam = std::min(1e8, lam * 5.0);
            }
        }
        if (!accepted) break;
    }
    return cur.norm2;
}

// Predictor-corrector continuation down in T
double continue_down(std::vector<double>& phi, double& T, double min_T,
                     double init_step = 0.1, double min_step = 1e-4) {
    const int M = (int)phi.size();
    double step = init_step;
    double n2 = lm_solve_phi(phi, T, 80, 1e-26);
    if (n2 > 1e-22) return n2;

    while (T > min_T && step >= min_step) {
        double T_try = std::max(min_T, T - step);
        double dT = T_try - T; // negative

        // Compute tangent predictor: Jphi * dphi = -J_T * dT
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
        for (int i = 0; i < 14; ++i) rhs[i] = JT[i] * dT;
        std::vector<double> phi_try = phi;
        if (solve14(G, rhs, y)) {
            for (int k = 0; k < M; ++k) {
                double dpk = 0.0;
                for (int i = 0; i < 14; ++i) dpk += Jphi[i * M + k] * y[i];
                phi_try[k] -= dpk;
            }
        }

        double n2_try = lm_solve_phi(phi_try, T_try, 60, 1e-26);
        if (n2_try < 1e-22) {
            phi.swap(phi_try);
            T = T_try;
            n2 = n2_try;
            step = std::min(0.25, step * 1.25);
        } else {
            // Also try without tangent predictor (plain warm start)
            std::vector<double> phi_try2 = phi;
            double n2_try2 = lm_solve_phi(phi_try2, T_try, 60, 1e-26);
            if (n2_try2 < 1e-22) {
                phi.swap(phi_try2);
                T = T_try;
                n2 = n2_try2;
                step = std::min(0.25, step * 1.15);
            } else {
                step *= 0.5;
            }
        }
    }
    return n2;
}

void save_pulse_txt(const std::string& path, double T, const std::vector<double>& phi) {
    std::ofstream f(path);
    f << std::setprecision(17) << T << " " << phi.size() << "\n";
    for (double p : phi) f << p << "\n";
}

void test_grad() {
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> uni(-3.0, 3.0), udt(0.05, 0.3);
    int M = 12;
    std::vector<double> phi(M), dt(M);
    for (int k = 0; k < M; ++k) { phi[k] = uni(rng); dt[k] = udt(rng); }
    std::vector<double> Jphi, Jdt;
    eval_all(phi, dt, true, &Jphi, &Jdt);
    double eps = 1e-7;
    double max_err_phi = 0.0, max_err_dt = 0.0;
    for (int k = 0; k < M; ++k) {
        auto p1 = phi, p2 = phi;
        p1[k] += eps; p2[k] -= eps;
        auto r1 = eval_all(p1, dt, false), r2 = eval_all(p2, dt, false);
        for (int i = 0; i < 14; ++i) {
            double fd = (r1.r[i] - r2.r[i]) / (2 * eps);
            max_err_phi = std::max(max_err_phi, std::abs(fd - Jphi[i * M + k]));
        }
        auto d1 = dt, d2 = dt;
        d1[k] += eps; d2[k] -= eps;
        auto q1 = eval_all(phi, d1, false), q2 = eval_all(phi, d2, false);
        for (int i = 0; i < 14; ++i) {
            double fd = (q1.r[i] - q2.r[i]) / (2 * eps);
            max_err_dt = std::max(max_err_dt, std::abs(fd - Jdt[i * M + k]));
        }
    }
    std::printf("Grad check: max_err_phi = %.3e, max_err_dt = %.3e\n", max_err_phi, max_err_dt);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--test-grad") {
        test_grad();
        return 0;
    }

    int M = (argc > 1) ? std::atoi(argv[1]) : 64;
    double T_start = (argc > 2) ? std::atof(argv[2]) : 16.0;
    int n_starts = (argc > 3) ? std::atoi(argv[3]) : 400;
    std::string out_file = (argc > 4) ? argv[4] : "best_pulse.txt";
    int seed_base = (argc > 5) ? std::atoi(argv[5]) : 1000;

    std::printf("Running multi-start LM + continuation: M=%d, T_start=%.3f, starts=%d, threads=%d\n",
                M, T_start, n_starts, omp_get_max_threads());
    std::fflush(stdout);

    double best_T = 1e9;
    std::vector<double> best_phi;
    std::mutex mtx;
    std::atomic<int> solved_init{0};
    std::vector<double> all_T;

    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < n_starts; ++s) {
        std::mt19937_64 rng(seed_base + s * 7919ULL);
        std::uniform_real_distribution<double> u_ang(-M_PI, M_PI);
        std::normal_distribution<double> norm(0.0, 1.0);

        std::vector<double> phi(M, 0.0);
        int init_type = s % 5;
        if (init_type == 0) {
            // Smooth Fourier modes (1..8)
            int K = 3 + (s % 8);
            for (int m = 1; m <= K; ++m) {
                double a = norm(rng) * 2.0 / m;
                double b = norm(rng) * 2.0 / m;
                for (int k = 0; k < M; ++k) {
                    double x = 2.0 * M_PI * (k + 0.5) / M;
                    phi[k] += a * std::cos(m * x) + b * std::sin(m * x);
                }
            }
        } else if (init_type == 1) {
            // Piecewise constant random blocks (4..12 blocks -> allows phase jumps!)
            int B = 4 + (s % 12);
            std::vector<double> vals(B);
            for (int b = 0; b < B; ++b) vals[b] = u_ang(rng);
            for (int k = 0; k < M; ++k) phi[k] = vals[(k * B) / M];
        } else if (init_type == 2) {
            // Antisymmetric smooth + jump
            int K = 2 + (s % 6);
            for (int m = 1; m <= K; ++m) {
                double a = norm(rng) * 2.5 / m;
                for (int k = 0; k < M; ++k) {
                    double x = M_PI * (k + 0.5) / M - 0.5 * M_PI;
                    phi[k] += a * std::sin(2 * m * x);
                }
            }
        } else if (init_type == 3) {
            // Random walk phase (continuous with varying detuning)
            double step_sd = 0.15 + 0.5 * ((s % 5) / 4.0);
            phi[0] = u_ang(rng);
            for (int k = 1; k < M; ++k) phi[k] = phi[k - 1] + norm(rng) * step_sd;
        } else {
            // Pure iid random phases
            for (int k = 0; k < M; ++k) phi[k] = u_ang(rng);
        }

        double T = T_start;
        double n2 = lm_solve_phi(phi, T, 150, 1e-26);
        if (n2 < 1e-22) {
            solved_init++;
            continue_down(phi, T, 7.5, 0.15, 1e-4);
            std::lock_guard<std::mutex> lock(mtx);
            all_T.push_back(T);
            if (T < best_T) {
                best_T = T;
                best_phi = phi;
                std::vector<double> dt(M, T / M);
                EvalResult ev = eval_all(best_phi, dt, false);
                std::printf("  [seed %d type=%d] NEW BEST T = %.8f | state_err2=%.2e deriv=%.2e infid=%.2e\n",
                            s, init_type, best_T, ev.state_err2, ev.deriv_norm, ev.infidelity);
                std::fflush(stdout);
                save_pulse_txt(out_file, best_T, best_phi);
            }
        }
    }

    std::sort(all_T.begin(), all_T.end());
    std::printf("Done! Initial feasible: %d/%d. Top 15 T values:\n", solved_init.load(), n_starts);
    for (int i = 0; i < std::min(15, (int)all_T.size()); ++i) {
        std::printf("  #%2d: %.8f\n", i + 1, all_T[i]);
    }
    return 0;
}
