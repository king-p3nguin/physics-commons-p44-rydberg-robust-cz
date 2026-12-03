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

struct Mat2 { cd a00, a01, a10, a11; };
inline Mat2 mul2(const Mat2& A, const Mat2& B) {
    return { A.a00*B.a00 + A.a01*B.a10, A.a00*B.a01 + A.a01*B.a11,
             A.a10*B.a00 + A.a11*B.a10, A.a10*B.a01 + A.a11*B.a11 };
}
inline Mat2 add2(const Mat2& A, const Mat2& B) {
    return { A.a00+B.a00, A.a01+B.a01, A.a10+B.a10, A.a11+B.a11 };
}
struct Vec4 { cd p0, p1, d0, d1; };
struct EvalResult {
    std::array<double, 14> r;
    double gate2, deriv2, norm2;
    double state_err2, deriv_norm, infidelity;
};
struct SystemTrace {
    Vec4 final_v;
    std::vector<Vec4> dv_dphi, dv_ddt;
};

void eval_system(const std::vector<double>& phi, const std::vector<double>& dt,
                 double alpha, bool need_jac, SystemTrace& out) {
    const int M = (int)phi.size();
    std::vector<Vec4> states(M + 1);
    states[0] = {cd(1,0), cd(0,0), cd(0,0), cd(0,0)};
    std::vector<double> c_arr(M), s_arr(M), th_arr(M);
    std::vector<cd> ep_arr(M);
    for (int k = 0; k < M; ++k) {
        double th = 0.5 * alpha * dt[k];
        double c = std::cos(th), s = std::sin(th);
        cd ep(std::cos(phi[k]), std::sin(phi[k]));
        c_arr[k] = c; s_arr[k] = s; th_arr[k] = th; ep_arr[k] = ep;
        cd g01 = cd(0,-1)*ep*s, g10 = cd(0,-1)*std::conj(ep)*s;
        double gp00 = -th*s;
        cd gp01 = cd(0,-1)*ep*(th*c), gp10 = cd(0,-1)*std::conj(ep)*(th*c);
        const Vec4& v = states[k]; Vec4& vn = states[k+1];
        vn.p0 = c*v.p0 + g01*v.p1;
        vn.p1 = g10*v.p0 + c*v.p1;
        vn.d0 = c*v.d0 + g01*v.d1 + gp00*v.p0 + gp01*v.p1;
        vn.d1 = g10*v.d0 + c*v.d1 + gp10*v.p0 + gp00*v.p1;
    }
    out.final_v = states[M];
    if (!need_jac) return;
    out.dv_dphi.resize(M);
    out.dv_ddt.resize(M);
    Mat2 P = {cd(1,0), cd(0,0), cd(0,0), cd(1,0)};
    Mat2 Q = {cd(0,0), cd(0,0), cd(0,0), cd(0,0)};
    for (int k = M - 1; k >= 0; --k) {
        double c = c_arr[k], s = s_arr[k], th = th_arr[k];
        cd ep = ep_arr[k], epc = std::conj(ep);
        const Vec4& v = states[k];
        {
            cd dg01 = ep*s, dg10 = -epc*s, dgp01 = ep*(th*c), dgp10 = -epc*(th*c);
            cd dp0 = dg01*v.p1, dp1 = dg10*v.p0;
            cd dd0 = dg01*v.d1 + dgp01*v.p1, dd1 = dg10*v.d0 + dgp10*v.p0;
            out.dv_dphi[k] = {
                P.a00*dp0 + P.a01*dp1, P.a10*dp0 + P.a11*dp1,
                Q.a00*dp0 + Q.a01*dp1 + P.a00*dd0 + P.a01*dd1,
                Q.a10*dp0 + Q.a11*dp1 + P.a10*dd0 + P.a11*dd1
            };
        }
        {
            double fac = 0.5 * alpha;
            double dg00 = -s, dgp00 = -s - th*c, a_off = c - th*s;
            cd dg01 = cd(0,-1)*ep*c, dg10 = cd(0,-1)*epc*c;
            cd dgp01 = cd(0,-1)*ep*a_off, dgp10 = cd(0,-1)*epc*a_off;
            cd dp0 = fac*(dg00*v.p0 + dg01*v.p1);
            cd dp1 = fac*(dg10*v.p0 + dg00*v.p1);
            cd dd0 = fac*(dg00*v.d0 + dg01*v.d1 + dgp00*v.p0 + dgp01*v.p1);
            cd dd1 = fac*(dg10*v.d0 + dg00*v.d1 + dgp10*v.p0 + dgp00*v.p1);
            out.dv_ddt[k] = {
                P.a00*dp0 + P.a01*dp1, P.a10*dp0 + P.a11*dp1,
                Q.a00*dp0 + Q.a01*dp1 + P.a00*dd0 + P.a01*dd1,
                Q.a10*dp0 + Q.a11*dp1 + P.a10*dd0 + P.a11*dd1
            };
        }
        Mat2 G = {cd(c,0), cd(0,-1)*ep*s, cd(0,-1)*epc*s, cd(c,0)};
        Mat2 Gp = {cd(-th*s,0), cd(0,-1)*ep*(th*c), cd(0,-1)*epc*(th*c), cd(-th*s,0)};
        Q = add2(mul2(Q, G), mul2(P, Gp));
        P = mul2(P, G);
    }
}

EvalResult eval_all(const std::vector<double>& phi, const std::vector<double>& dt,
                    bool need_jac, std::vector<double>* Jphi = nullptr,
                    std::vector<double>* Jdt = nullptr) {
    static const double SQRT2 = std::sqrt(2.0);
    SystemTrace t1, t2;
    eval_system(phi, dt, 1.0, need_jac, t1);
    eval_system(phi, dt, SQRT2, need_jac, t2);
    const Vec4 &v1 = t1.final_v, &v2 = t2.final_v;
    cd cz = v2.p0 + v1.p0 * v1.p0;
    EvalResult res;
    res.r = {
        v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
        v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
        v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag()
    };
    res.gate2 = 0; for (int i = 0; i < 6; ++i) res.gate2 += res.r[i]*res.r[i];
    res.deriv2 = 0; for (int i = 6; i < 14; ++i) res.deriv2 += res.r[i]*res.r[i];
    res.norm2 = res.gate2 + res.deriv2;

    double a_abs = std::abs(v1.p0);
    cd z = (a_abs > 1e-15) ? (v1.p0 / a_abs) : cd(1,0);
    cd z2 = z * z;
    res.state_err2 = std::max(std::norm(v1.p0 - z) + std::norm(v1.p1),
                              std::norm(v2.p0 + z2) + std::norm(v2.p1));
    double d1e = std::norm(v1.d0) + std::norm(v1.d1);
    double d2e = 0.25 * (std::norm(v2.d0) + std::norm(v2.d1) + std::norm(v2.p1));
    res.deriv_norm = std::sqrt(std::max(d1e, d2e));
    cd ov = cd(1,0) + 2.0*std::conj(z)*v1.p0 - std::conj(z2)*v2.p0;
    res.infidelity = std::max(0.0, 1.0 - std::norm(ov)/16.0);

    if (need_jac) {
        const int M = (int)phi.size();
        if (Jphi) {
            Jphi->resize(14 * M);
            for (int k = 0; k < M; ++k) {
                const Vec4 &g1 = t1.dv_dphi[k], &g2 = t2.dv_dphi[k];
                cd dcz = g2.p0 + 2.0*v1.p0*g1.p0;
                double col[14] = {
                    g1.p1.real(), g1.p1.imag(), g2.p1.real(), g2.p1.imag(), dcz.real(), dcz.imag(),
                    g1.d0.real(), g1.d0.imag(), g1.d1.real(), g1.d1.imag(),
                    g2.d0.real(), g2.d0.imag(), g2.d1.real(), g2.d1.imag()
                };
                for (int i = 0; i < 14; ++i) (*Jphi)[i*M + k] = col[i];
            }
        }
        if (Jdt) {
            Jdt->resize(14 * M);
            for (int k = 0; k < M; ++k) {
                const Vec4 &g1 = t1.dv_ddt[k], &g2 = t2.dv_ddt[k];
                cd dcz = g2.p0 + 2.0*v1.p0*g1.p0;
                double col[14] = {
                    g1.p1.real(), g1.p1.imag(), g2.p1.real(), g2.p1.imag(), dcz.real(), dcz.imag(),
                    g1.d0.real(), g1.d0.imag(), g1.d1.real(), g1.d1.imag(),
                    g2.d0.real(), g2.d0.imag(), g2.d1.real(), g2.d1.imag()
                };
                for (int i = 0; i < 14; ++i) (*Jdt)[i*M + k] = col[i];
            }
        }
    }
    return res;
}

template <int N>
bool solveN(double A[N][N], const double b[N], double x[N]) {
    double M[N][N+1];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) M[i][j] = A[i][j];
        M[i][N] = b[i];
    }
    for (int col = 0; col < N; ++col) {
        int piv = col; double best = std::abs(M[col][col]);
        for (int row = col + 1; row < N; ++row)
            if (std::abs(M[row][col]) > best) { best = std::abs(M[row][col]); piv = row; }
        if (best < 1e-30) return false;
        if (piv != col) for (int j = col; j <= N; ++j) std::swap(M[col][j], M[piv][j]);
        double inv = 1.0 / M[col][col];
        for (int row = col + 1; row < N; ++row) {
            double f = M[row][col] * inv;
            for (int j = col + 1; j <= N; ++j) M[row][j] -= f * M[col][j];
        }
    }
    for (int i = N - 1; i >= 0; --i) {
        double s = M[i][N];
        for (int j = i + 1; j < N; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

// Weighted dual LM: minimize w_gate * gate2 + w_deriv * deriv2
double weighted_lm(std::vector<double>& phi, double T, double w_gate, double w_deriv,
                   int max_iter, double tol = 1e-26) {
    const int M = (int)phi.size();
    std::vector<double> dt(M, T / M);
    std::vector<double> J;
    EvalResult cur = eval_all(phi, dt, true, &J);
    double sg = std::sqrt(w_gate), sd = std::sqrt(w_deriv);
    auto obj = [&](const EvalResult& e) { return w_gate * e.gate2 + w_deriv * e.deriv2; };
    double cur_obj = obj(cur);
    double lam = 1e-3;
    for (int it = 0; it < max_iter; ++it) {
        if (cur_obj < tol) break;
        double w[14];
        for (int i = 0; i < 6; ++i) w[i] = sg;
        for (int i = 6; i < 14; ++i) w[i] = sd;
        double G[14][14], wr[14];
        for (int i = 0; i < 14; ++i) {
            wr[i] = w[i] * cur.r[i];
            for (int j = i; j < 14; ++j) {
                double s = 0;
                for (int k = 0; k < M; ++k) s += J[i*M+k] * J[j*M+k];
                G[i][j] = G[j][i] = w[i] * w[j] * s;
            }
        }
        bool acc = false;
        for (int tr = 0; tr < 12; ++tr) {
            double A[14][14];
            for (int i = 0; i < 14; ++i) {
                for (int j = 0; j < 14; ++j) A[i][j] = G[i][j];
                A[i][i] += lam;
            }
            double y[14];
            if (!solveN<14>(A, wr, y)) { lam *= 10.0; continue; }
            std::vector<double> pn = phi;
            for (int k = 0; k < M; ++k) {
                double st = 0;
                for (int i = 0; i < 14; ++i) st += w[i] * J[i*M+k] * y[i];
                pn[k] -= st;
            }
            EvalResult nxt = eval_all(pn, dt, false);
            double no = obj(nxt);
            if (no < cur_obj) {
                phi.swap(pn);
                cur = eval_all(phi, dt, true, &J);
                cur_obj = no;
                lam = std::max(1e-14, lam * 0.35);
                acc = true;
                break;
            } else lam = std::min(1e10, lam * 5.0);
        }
        if (!acc) break;
    }
    return cur_obj;
}

// L-BFGS minimizer for general smooth f(x) -> (val, grad)
template <typename Func>
double lbfgs_minimize(std::vector<double>& x, Func&& fg, int max_iter, int hist = 15, double gtol = 1e-11) {
    const int n = (int)x.size();
    std::vector<double> g(n), x_new(n), g_new(n), q(n), d(n);
    std::vector<std::vector<double>> s_list, y_list;
    std::vector<double> rho_list;

    double f = fg(x, g);
    for (int it = 0; it < max_iter; ++it) {
        double gnorm = 0;
        for (double v : g) gnorm += v * v;
        if (std::sqrt(gnorm) < gtol) break;

        // Two-loop recursion
        q = g;
        int m = (int)s_list.size();
        std::vector<double> alpha(m);
        for (int i = m - 1; i >= 0; --i) {
            double dot = 0;
            for (int j = 0; j < n; ++j) dot += s_list[i][j] * q[j];
            alpha[i] = rho_list[i] * dot;
            for (int j = 0; j < n; ++j) q[j] -= alpha[i] * y_list[i][j];
        }
        double gamma = 1.0;
        if (m > 0) {
            double sy = 0, yy = 0;
            for (int j = 0; j < n; ++j) {
                sy += s_list.back()[j] * y_list.back()[j];
                yy += y_list.back()[j] * y_list.back()[j];
            }
            if (yy > 1e-30) gamma = sy / yy;
        }
        for (int j = 0; j < n; ++j) d[j] = -gamma * q[j];
        for (int i = 0; i < m; ++i) {
            double dot = 0;
            for (int j = 0; j < n; ++j) dot += y_list[i][j] * d[j];
            double beta = rho_list[i] * dot;
            for (int j = 0; j < n; ++j) d[j] += s_list[i][j] * (alpha[i] - beta);
        }
        double dg = 0;
        for (int j = 0; j < n; ++j) dg += d[j] * g[j];
        if (dg >= 0) {
            s_list.clear(); y_list.clear(); rho_list.clear();
            for (int j = 0; j < n; ++j) d[j] = -g[j];
            dg = -gnorm;
        }
        // Backtracking Armijo line search
        double step = 1.0;
        double f_new = f;
        bool ok = false;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < n; ++j) x_new[j] = x[j] + step * d[j];
            f_new = fg(x_new, g_new);
            if (std::isfinite(f_new) && f_new <= f + 1e-4 * step * dg) { ok = true; break; }
            step *= 0.5;
        }
        if (!ok) {
            if (m > 0) { s_list.clear(); y_list.clear(); rho_list.clear(); continue; }
            break;
        }
        std::vector<double> sk(n), yk(n);
        double sy = 0;
        for (int j = 0; j < n; ++j) {
            sk[j] = x_new[j] - x[j];
            yk[j] = g_new[j] - g[j];
            sy += sk[j] * yk[j];
        }
        x.swap(x_new); g.swap(g_new); f = f_new;
        if (sy > 1e-24) {
            if ((int)s_list.size() >= hist) {
                s_list.erase(s_list.begin());
                y_list.erase(y_list.begin());
                rho_list.erase(rho_list.begin());
            }
            s_list.push_back(std::move(sk));
            y_list.push_back(std::move(yk));
            rho_list.push_back(1.0 / sy);
        }
    }
    return f;
}

double continue_down_phi(std::vector<double>& phi, double& T, double min_T = 7.5) {
    const int M = (int)phi.size();
    double step = 0.08;
    double n2 = weighted_lm(phi, T, 1.0, 1.0, 100, 1e-26);
    if (n2 > 1e-20) return n2;
    while (T > min_T && step >= 1e-5) {
        double T_try = std::max(min_T, T - step);
        std::vector<double> dt(M, T / M);
        std::vector<double> Jphi, Jdt;
        eval_all(phi, dt, true, &Jphi, &Jdt);
        double JT[14] = {0};
        for (int i = 0; i < 14; ++i) {
            double s = 0; for (int k = 0; k < M; ++k) s += Jdt[i*M+k];
            JT[i] = s / M;
        }
        double G[14][14], rhs[14], y[14];
        for (int i = 0; i < 14; ++i) {
            rhs[i] = JT[i] * (T_try - T);
            for (int j = i; j < 14; ++j) {
                double s = 0; for (int k = 0; k < M; ++k) s += Jphi[i*M+k] * Jphi[j*M+k];
                G[i][j] = G[j][i] = s;
            }
            G[i][i] += 1e-8;
        }
        std::vector<double> ptry = phi;
        if (solveN<14>(G, rhs, y)) {
            for (int k = 0; k < M; ++k) {
                double dp = 0; for (int i = 0; i < 14; ++i) dp += Jphi[i*M+k] * y[i];
                ptry[k] -= dp;
            }
        }
        double n2t = weighted_lm(ptry, T_try, 1.0, 1.0, 70, 1e-26);
        if (n2t < 1e-20) {
            phi.swap(ptry); T = T_try; n2 = n2t; step = std::min(0.25, step * 1.25);
        } else {
            ptry = phi;
            n2t = weighted_lm(ptry, T_try, 1.0, 1.0, 70, 1e-26);
            if (n2t < 1e-20) {
                phi.swap(ptry); T = T_try; n2 = n2t; step = std::min(0.25, step * 1.15);
            } else step *= 0.5;
        }
    }
    return n2;
}

void init_diverse(std::mt19937_64& rng, int s, int M, double T, std::vector<double>& phi) {
    std::uniform_real_distribution<double> u_ang(-M_PI, M_PI), u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    phi.assign(M, 0.0);
    int fam = s % 10;
    if (fam == 0) {
        double det = (u01(rng)*2 - 1) * 6.0;
        int K = 2 + (s/10)%8;
        for (int k = 0; k < M; ++k) phi[k] = det * T * (k + 0.5) / M;
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng)*2.5/m, b = norm(rng)*2.5/m;
            for (int k = 0; k < M; ++k) {
                double x = 2*M_PI*(k+0.5)/M;
                phi[k] += a*std::cos(m*x) + b*std::sin(m*x);
            }
        }
    } else if (fam == 1) {
        int B = 4 + (s/10)%20;
        std::vector<double> v(B); for (auto& z : v) z = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = v[(k*B)/M];
    } else if (fam == 2) {
        // Discrete pi jumps (BB1/CORPSE/SK1 style!) with random cut points
        int B = 5 + (s/10)%14;
        std::vector<double> cuts(B - 1);
        for (auto& c : cuts) c = u01(rng);
        std::sort(cuts.begin(), cuts.end());
        std::vector<double> vals(B);
        for (int b = 0; b < B; ++b) vals[b] = (b % 2) * M_PI + ((s & 16) ? u_ang(rng)*0.5 : 0.0);
        for (int k = 0; k < M; ++k) {
            double f = (k + 0.5) / M;
            int idx = (int)(std::lower_bound(cuts.begin(), cuts.end(), f) - cuts.begin());
            phi[k] = vals[idx];
        }
    } else if (fam == 3) {
        // Large winding number W = +/- 1..6 + modulation
        int W = 1 + (s/10)%6; if (s & 16) W = -W;
        double A = 0.5 + 3.0 * u01(rng), ph0 = u_ang(rng);
        int freq = 1 + (s/20)%5;
        for (int k = 0; k < M; ++k) {
            double x = (k + 0.5) / M;
            phi[k] = 2*M_PI*W*x + A*std::sin(2*M_PI*freq*x + ph0);
        }
    } else if (fam == 4) {
        // High-frequency bang-bang alternating signs
        int period = 2 + (s/10)%10;
        double ph_a = u_ang(rng), ph_b = ph_a + M_PI + norm(rng)*0.5;
        for (int k = 0; k < M; ++k) phi[k] = ((k / period) % 2 == 0) ? ph_a : ph_b;
    } else if (fam == 5) {
        for (int k = 0; k < M; ++k) phi[k] = u_ang(rng);
    } else if (fam == 6) {
        // Time-symmetric or antisymmetric with arbitrary jumps
        int half = (M + 1) / 2;
        bool anti = (s & 16) != 0;
        double shift = u_ang(rng);
        int B = 3 + (s/32)%10;
        std::vector<double> v(B); for (auto& z : v) z = u_ang(rng);
        for (int k = 0; k < half; ++k) phi[k] = v[(k*B)/half];
        for (int k = half; k < M; ++k) {
            int r = M - 1 - k;
            phi[k] = anti ? (-phi[r] + shift) : (phi[r] + shift);
        }
    } else if (fam == 7) {
        // Smooth symmetric/antisymmetric
        int K = 2 + (s/10)%7;
        bool odd = (s & 16) != 0;
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng) * 3.0 / m;
            for (int k = 0; k < M; ++k) {
                double x = M_PI * ((k + 0.5)/M - 0.5);
                phi[k] += a * (odd ? std::sin((2*m-1)*x) : std::cos((2*m-1)*x));
            }
        }
    } else if (fam == 8) {
        // Piecewise linear chirp with jumps
        int B = 3 + (s/10)%8;
        std::vector<double> a(B), b(B);
        for (int j = 0; j < B; ++j) { a[j] = u_ang(rng); b[j] = norm(rng)*3.0; }
        for (int k = 0; k < M; ++k) {
            int j = (k * B) / M;
            double loc = (double)(k * B - j * M) / M;
            phi[k] = a[j] + b[j] * loc;
        }
    } else {
        // 3-lobe or 4-lobe composite
        int L = 3 + (s/10)%3;
        int sz = std::max(1, M / L);
        std::vector<double> base(sz, 0.0);
        for (int m = 1; m <= 4; ++m) {
            double a = norm(rng)*2.0/m, b = norm(rng)*2.0/m;
            for (int k = 0; k < sz; ++k) base[k] += a*std::cos(2*M_PI*m*k/sz) + b*std::sin(2*M_PI*m*k/sz);
        }
        std::vector<double> off(L); for (auto& o : off) o = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = base[k % sz] + off[std::min(L-1, k/sz)];
    }
}

void save_pulse(const std::string& path, double T, const std::vector<double>& phi) {
    std::ofstream f(path);
    f << std::setprecision(17) << T << " " << phi.size() << "\n";
    for (double p : phi) f << p << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "--cz-curve") {
        // --cz-curve <M> <n_starts> <seed>
        // For T in {8.5, 9.5, 10.5, 11.5, 12.0, 12.5, 13.0, 13.5, 13.8, 14.0, 14.15, 14.25, 14.32, 14.35}
        // minimize deriv2 subject to exact CZ gate (gate2 = 0)!
        int M = std::atoi(argv[2]);
        int n_starts = std::atoi(argv[3]);
        int seed_base = std::atoi(argv[4]);
        std::vector<double> Ts = {9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 13.8, 14.0, 14.15, 14.25, 14.30, 14.34, 14.36};
        for (double T : Ts) {
            double best_d2 = 1e9, best_g2 = 1e9;
            int best_s = -1, hits = 0;
            std::vector<double> best_phi;
            std::mutex mtx;
            #pragma omp parallel for schedule(dynamic)
            for (int s = 0; s < n_starts; ++s) {
                std::mt19937_64 rng(seed_base + s * 100003ULL + (int)(T * 1000));
                std::vector<double> phi;
                init_diverse(rng, s, M, T, phi);
                // Stage 1: get onto exact CZ manifold (gate only)
                double gobj = weighted_lm(phi, T, 1.0, 0.0, 80, 1e-24);
                if (gobj > 1e-12) continue;
                // Stage 2: minimize deriv2 while keeping gate exact (W_gate = 1e4)
                weighted_lm(phi, T, 1e4, 1.0, 180, 1e-26);
                // Stage 3: polish unweighted if close
                std::vector<double> dt(M, T / M);
                EvalResult ev = eval_all(phi, dt, false);
                if (ev.deriv2 < 1e-2) {
                    weighted_lm(phi, T, 1.0, 1.0, 150, 1e-28);
                    ev = eval_all(phi, dt, false);
                }
                if (ev.gate2 < 1e-12) {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (ev.norm2 < 1e-20) hits++;
                    if (ev.deriv2 < best_d2) {
                        best_d2 = ev.deriv2; best_g2 = ev.gate2; best_s = s; best_phi = phi;
                    }
                }
            }
            std::printf("T=%6.2f | hits=%4d/%d | min ||D|| = %.6e (gate2=%.2e, seed=%d fam=%d)\n",
                        T, hits, n_starts, std::sqrt(best_d2), best_g2, best_s, best_s >= 0 ? best_s % 10 : -1);
            std::fflush(stdout);
            if (hits > 0 && T < 14.34) {
                char fn[256];
                std::snprintf(fn, sizeof(fn), "czhit_T%.2f.txt", T);
                save_pulse(fn, T, best_phi);
            }
        }
        return 0;
    }

    if (mode == "--alm") {
        // --alm <M> <n_starts> <out_file> <seed>
        // Augmented Lagrangian with FREE T (allows tunneling across infeasible regions!)
        int M = std::atoi(argv[2]);
        int n_starts = std::atoi(argv[3]);
        std::string out_file = argv[4];
        int seed_base = std::atoi(argv[5]);
        std::printf("Running Augmented Lagrangian (free T) tunneling search: M=%d, starts=%d, threads=%d\n",
                    M, n_starts, omp_get_max_threads());
        std::fflush(stdout);

        double best_T = 1e9;
        std::vector<double> all_T;
        std::mutex mtx;
        std::atomic<int> solved{0};

        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < n_starts; ++s) {
            std::mt19937_64 rng(seed_base + s * 791913ULL);
            std::uniform_real_distribution<double> uT(8.0, 22.0);
            double T0 = uT(rng);
            std::vector<double> phi;
            init_diverse(rng, s, M, T0, phi);

            // Optimize x = [phi_0..phi_{M-1}, T]
            std::vector<double> x(M + 1);
            for (int k = 0; k < M; ++k) x[k] = phi[k];
            x[M] = T0;

            std::array<double, 14> lam{};
            double rhos[6] = {0.5, 3.0, 20.0, 150.0, 1200.0, 10000.0};
            double wg_scale = 4.0; // balance gate vs deriv
            for (int stage = 0; stage < 6; ++stage) {
                double rho = rhos[stage];
                auto fg = [&](const std::vector<double>& xv, std::vector<double>& gv) -> double {
                    double Tv = xv[M];
                    if (Tv < 6.0 || Tv > 38.0) return 1e30;
                    std::vector<double> pv(xv.begin(), xv.begin() + M);
                    std::vector<double> dt(M, Tv / M);
                    std::vector<double> Jphi, Jdt;
                    EvalResult ev = eval_all(pv, dt, true, &Jphi, &Jdt);
                    double val = Tv;
                    double w[14];
                    for (int i = 0; i < 6; ++i) w[i] = wg_scale;
                    for (int i = 6; i < 14; ++i) w[i] = 1.0;
                    double c[14];
                    for (int i = 0; i < 14; ++i) {
                        double ri = w[i] * ev.r[i];
                        val += lam[i] * ri + 0.5 * rho * ri * ri;
                        c[i] = w[i] * (lam[i] + rho * ri);
                    }
                    gv.assign(M + 1, 0.0);
                    for (int k = 0; k < M; ++k) {
                        double gp = 0;
                        for (int i = 0; i < 14; ++i) gp += c[i] * Jphi[i*M + k];
                        gv[k] = gp;
                    }
                    double gT = 1.0;
                    for (int i = 0; i < 14; ++i) {
                        double jt = 0;
                        for (int k = 0; k < M; ++k) jt += Jdt[i*M + k];
                        gT += c[i] * (jt / M);
                    }
                    gv[M] = gT;
                    return val;
                };
                lbfgs_minimize(x, fg, 120, 15, 1e-10);
                // Update multipliers
                double Tv = std::clamp(x[M], 6.5, 35.0);
                x[M] = Tv;
                std::vector<double> pv(x.begin(), x.begin() + M), dt(M, Tv / M);
                EvalResult ev = eval_all(pv, dt, false);
                for (int i = 0; i < 14; ++i) {
                    double wi = (i < 6) ? wg_scale : 1.0;
                    lam[i] = std::clamp(lam[i] + rho * wi * ev.r[i], -1e5, 1e5);
                }
            }

            // Polish with exact LM and continue down
            double T = std::clamp(x[M], 7.5, 35.0);
            for (int k = 0; k < M; ++k) phi[k] = x[k];
            double n2 = weighted_lm(phi, T, 1.0, 1.0, 120, 1e-26);
            if (n2 < 1e-20) {
                solved++;
                continue_down_phi(phi, T, 7.5);
                std::lock_guard<std::mutex> lk(mtx);
                all_T.push_back(T);
                if (T < best_T) {
                    best_T = T;
                    std::vector<double> dt(M, T / M);
                    EvalResult ev = eval_all(phi, dt, false);
                    std::printf("  [ALM seed=%d fam=%d T0=%.2f] NEW BEST T=%.8f | se2=%.2e d=%.2e\n",
                                s, s%10, T0, best_T, ev.state_err2, ev.deriv_norm);
                    std::fflush(stdout);
                    save_pulse(out_file, best_T, phi);
                }
            }
        }
        std::sort(all_T.begin(), all_T.end());
        std::printf("ALM finished: solved=%d/%d. Distinct local minima (grouped by 0.01):\n",
                    solved.load(), n_starts);
        int shown = 0;
        for (size_t i = 0; i < all_T.size(); ) {
            size_t j = i;
            while (j < all_T.size() && all_T[j] - all_T[i] < 0.01) ++j;
            if (shown < 30) {
                std::printf("  T=%.6f .. %.6f  (count=%zu)\n", all_T[i], all_T[j-1], j - i);
                shown++;
            }
            i = j;
        }
        return 0;
    }

    return 1;
}
