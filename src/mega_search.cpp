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
static const double SQRT2 = std::sqrt(2.0);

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

double weighted_lm_gen(std::vector<double>& phi, std::vector<double>& s_dt,
                       bool opt_dt, double w_gate, double w_deriv,
                       int max_iter, double tol = 1e-26) {
    const int M = (int)phi.size();
    auto get_dt = [&](const std::vector<double>& sv) {
        std::vector<double> dt(M);
        for (int k = 0; k < M; ++k) dt[k] = sv[k] * sv[k];
        return dt;
    };
    std::vector<double> dt = get_dt(s_dt);
    std::vector<double> Jphi, Jdt;
    EvalResult cur = eval_all(phi, dt, true, &Jphi, opt_dt ? &Jdt : nullptr);
    double sg = std::sqrt(w_gate), sd = std::sqrt(w_deriv);
    auto obj = [&](const EvalResult& e) { return w_gate * e.gate2 + w_deriv * e.deriv2; };
    double cur_obj = obj(cur);
    double lam = 1e-3;
    const int Nvar = opt_dt ? 2*M : M;
    std::vector<double> Jf(14 * Nvar);
    auto build_J = [&]() {
        for (int i = 0; i < 14; ++i) {
            for (int k = 0; k < M; ++k) Jf[i*Nvar + k] = Jphi[i*M + k];
            if (opt_dt) for (int k = 0; k < M; ++k) Jf[i*Nvar + M + k] = 2.0 * s_dt[k] * Jdt[i*M + k];
        }
    };
    build_J();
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
                for (int k = 0; k < Nvar; ++k) s += Jf[i*Nvar+k] * Jf[j*Nvar+k];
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
            std::vector<double> pn = phi, sn = s_dt;
            for (int k = 0; k < M; ++k) {
                double st = 0;
                for (int i = 0; i < 14; ++i) st += w[i] * Jf[i*Nvar+k] * y[i];
                pn[k] -= st;
                if (opt_dt) {
                    double ss = 0;
                    for (int i = 0; i < 14; ++i) ss += w[i] * Jf[i*Nvar+M+k] * y[i];
                    sn[k] -= ss;
                }
            }
            auto dtn = get_dt(sn);
            double Tn = 0; for (double v : dtn) Tn += v;
            if (Tn > 39.0 || Tn < 0.1) { lam *= 5.0; continue; }
            EvalResult nxt = eval_all(pn, dtn, false);
            double no = obj(nxt);
            if (no < cur_obj) {
                phi.swap(pn); s_dt.swap(sn); dt.swap(dtn);
                cur = eval_all(phi, dt, true, &Jphi, opt_dt ? &Jdt : nullptr);
                build_J();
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

template <typename Func>
double lbfgs_minimize(std::vector<double>& x, Func&& fg, int max_iter, int hist = 15, double gtol = 1e-11) {
    const int n = (int)x.size();
    std::vector<double> g(n), x_new(n), g_new(n), q(n), d(n);
    std::vector<std::vector<double>> s_list, y_list;
    std::vector<double> rho_list;
    double f = fg(x, g);
    for (int it = 0; it < max_iter; ++it) {
        double gnorm = 0; for (double v : g) gnorm += v*v;
        if (std::sqrt(gnorm) < gtol) break;
        q = g; int m = (int)s_list.size();
        std::vector<double> alpha(m);
        for (int i = m - 1; i >= 0; --i) {
            double dot = 0; for (int j = 0; j < n; ++j) dot += s_list[i][j] * q[j];
            alpha[i] = rho_list[i] * dot;
            for (int j = 0; j < n; ++j) q[j] -= alpha[i] * y_list[i][j];
        }
        double gamma = 1.0;
        if (m > 0) {
            double sy = 0, yy = 0;
            for (int j = 0; j < n; ++j) { sy += s_list.back()[j]*y_list.back()[j]; yy += y_list.back()[j]*y_list.back()[j]; }
            if (yy > 1e-30) gamma = sy / yy;
        }
        for (int j = 0; j < n; ++j) d[j] = -gamma * q[j];
        for (int i = 0; i < m; ++i) {
            double dot = 0; for (int j = 0; j < n; ++j) dot += y_list[i][j] * d[j];
            double beta = rho_list[i] * dot;
            for (int j = 0; j < n; ++j) d[j] += s_list[i][j] * (alpha[i] - beta);
        }
        double dg = 0; for (int j = 0; j < n; ++j) dg += d[j] * g[j];
        if (dg >= 0) {
            s_list.clear(); y_list.clear(); rho_list.clear();
            for (int j = 0; j < n; ++j) d[j] = -g[j];
            dg = -gnorm;
        }
        double step = 1.0, f_new = f; bool ok = false;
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
        std::vector<double> sk(n), yk(n); double sy = 0;
        for (int j = 0; j < n; ++j) { sk[j] = x_new[j]-x[j]; yk[j] = g_new[j]-g[j]; sy += sk[j]*yk[j]; }
        x.swap(x_new); g.swap(g_new); f = f_new;
        if (sy > 1e-24) {
            if ((int)s_list.size() >= hist) { s_list.erase(s_list.begin()); y_list.erase(y_list.begin()); rho_list.erase(rho_list.begin()); }
            s_list.push_back(std::move(sk)); y_list.push_back(std::move(yk)); rho_list.push_back(1.0 / sy);
        }
    }
    return f;
}

void save_vardt(const std::string& path, const std::vector<double>& phi, const std::vector<double>& dt) {
    double T = 0; for (double v : dt) T += v;
    std::ofstream f(path);
    f << std::setprecision(17) << T << " " << phi.size() << "\n";
    for (size_t k = 0; k < phi.size(); ++k) f << dt[k] << " " << phi[k] << "\n";
}

// =========================================================================
// EXACT PONTRYAGIN MAXIMUM PRINCIPLE (PMP) ODE SHOOTING
// State: y = (v1[4], v2[4], lam1[4], lam2[4]) = 16 complex = 32 real
// =========================================================================
struct PMPState {
    cd v1[4], v2[4];     // (p0, p1, d0, d1)
    cd l1[4], l2[4];     // (mu0, mu1, nu0, nu1)
};

inline cd pmp_switching(const PMPState& s) {
    // Re( (A + B*) Omega ) maximized at Omega = (A* + B) / |A* + B|
    // For each alpha:
    // A = (-i*alpha/2) * (conj(mu0)*p1 + conj(nu0)*(d1+p1))
    // B = (-i*alpha/2) * (conj(mu1)*p0 + conj(nu1)*(d0+p0))
    // A* + B = (i*alpha/2) * (mu0*conj(p1) + nu0*conj(d1+p1) - conj(mu1)*p0 - conj(nu1)*(d0+p0))
    auto term = [](const cd v[4], const cd l[4], double alpha) -> cd {
        cd z = l[0]*std::conj(v[1]) + l[2]*std::conj(v[3] + v[1])
             - std::conj(l[1])*v[0] - std::conj(l[3])*(v[2] + v[0]);
        return cd(0.0, 0.5 * alpha) * z;
    };
    return term(s.v1, s.l1, 1.0) + term(s.v2, s.l2, SQRT2);
}

inline void pmp_rhs(const PMPState& s, PMPState& ds, double eps_reg = 1e-12) {
    cd S = pmp_switching(s);
    double nS = std::abs(S);
    cd om = (nS > eps_reg) ? (S / nS) : cd(1.0, 0.0);
    cd omc = std::conj(om);

    auto step_sys = [&](const cd v[4], const cd l[4], cd dv[4], cd dl[4], double alpha) {
        cd c1 = cd(0.0, -0.5 * alpha) * om;
        cd c2 = cd(0.0, -0.5 * alpha) * omc;
        dv[0] = c1 * v[1];
        dv[1] = c2 * v[0];
        dv[2] = c1 * (v[3] + v[1]);
        dv[3] = c2 * (v[2] + v[0]);
        dl[2] = c1 * l[3];
        dl[3] = c2 * l[2];
        dl[0] = c1 * (l[1] + l[3]);
        dl[1] = c2 * (l[0] + l[2]);
    };
    step_sys(s.v1, s.l1, ds.v1, ds.l1, 1.0);
    step_sys(s.v2, s.l2, ds.v2, ds.l2, SQRT2);
}

inline PMPState pmp_add(const PMPState& a, const PMPState& b, double sc) {
    PMPState r;
    for (int i = 0; i < 4; ++i) {
        r.v1[i] = a.v1[i] + sc*b.v1[i];
        r.v2[i] = a.v2[i] + sc*b.v2[i];
        r.l1[i] = a.l1[i] + sc*b.l1[i];
        r.l2[i] = a.l2[i] + sc*b.l2[i];
    }
    return r;
}

inline double pmp_norm2(const PMPState& s, double w_gate = 1.0) {
    cd cz = s.v2[0] + s.v1[0] * s.v1[0];
    double g2 = std::norm(s.v1[1]) + std::norm(s.v2[1]) + std::norm(cz);
    double d2 = std::norm(s.v1[2]) + std::norm(s.v1[3]) + std::norm(s.v2[2]) + std::norm(s.v2[3]);
    return w_gate * g2 + d2;
}

// Integrate PMP from t=0 to T with Nsteps RK4 steps, returning minimum norm2 for t >= Tmin
void pmp_shoot(const double lam0[16], double Tmax, double Tmin, int Nsteps,
               double& best_n2, double& best_t, double& best_g2, double& best_d2,
               std::vector<double>* out_phi = nullptr) {
    PMPState s{};
    s.v1[0] = cd(1,0); s.v2[0] = cd(1,0);
    for (int i = 0; i < 4; ++i) {
        s.l1[i] = cd(lam0[2*i], lam0[2*i+1]);
        s.l2[i] = cd(lam0[8+2*i], lam0[8+2*i+1]);
    }
    double h = Tmax / Nsteps;
    best_n2 = 1e9; best_t = Tmax; best_g2 = 1e9; best_d2 = 1e9;
    if (out_phi) out_phi->clear();
    for (int step = 0; step < Nsteps; ++step) {
        if (out_phi) {
            cd S = pmp_switching(s);
            out_phi->push_back(std::arg(S));
        }
        PMPState k1, k2, k3, k4;
        pmp_rhs(s, k1);
        pmp_rhs(pmp_add(s, k1, 0.5*h), k2);
        pmp_rhs(pmp_add(s, k2, 0.5*h), k3);
        pmp_rhs(pmp_add(s, k3, h), k4);
        for (int i = 0; i < 4; ++i) {
            s.v1[i] += (h/6.0)*(k1.v1[i] + 2.0*k2.v1[i] + 2.0*k3.v1[i] + k4.v1[i]);
            s.v2[i] += (h/6.0)*(k1.v2[i] + 2.0*k2.v2[i] + 2.0*k3.v2[i] + k4.v2[i]);
            s.l1[i] += (h/6.0)*(k1.l1[i] + 2.0*k2.l1[i] + 2.0*k3.l1[i] + k4.l1[i]);
            s.l2[i] += (h/6.0)*(k1.l2[i] + 2.0*k2.l2[i] + 2.0*k3.l2[i] + k4.l2[i]);
        }
        double t = (step + 1) * h;
        if (t >= Tmin) {
            cd cz = s.v2[0] + s.v1[0]*s.v1[0];
            double g2 = std::norm(s.v1[1]) + std::norm(s.v2[1]) + std::norm(cz);
            double d2 = std::norm(s.v1[2]) + std::norm(s.v1[3]) + std::norm(s.v2[2]) + std::norm(s.v2[3]);
            double n2 = 4.0*g2 + d2;
            if (n2 < best_n2) { best_n2 = n2; best_t = t; best_g2 = g2; best_d2 = d2; }
        }
    }
}

void init_diverse(std::mt19937_64& rng, int s, int M, double T, std::vector<double>& phi) {
    std::uniform_real_distribution<double> u_ang(-M_PI, M_PI), u01(0.0, 1.0);
    std::normal_distribution<double> norm(0.0, 1.0);
    phi.assign(M, 0.0);
    int fam = s % 8;
    if (fam == 0) {
        double det = (u01(rng)*2 - 1) * 8.0;
        int K = 2 + (s/8)%8;
        for (int k = 0; k < M; ++k) phi[k] = det * T * (k + 0.5) / M;
        for (int m = 1; m <= K; ++m) {
            double a = norm(rng)*2.5/m, b = norm(rng)*2.5/m;
            for (int k = 0; k < M; ++k) {
                double x = 2*M_PI*(k+0.5)/M;
                phi[k] += a*std::cos(m*x) + b*std::sin(m*x);
            }
        }
    } else if (fam == 1) {
        for (int k = 0; k < M; ++k) phi[k] = u_ang(rng);
    } else if (fam == 2) {
        // Composite alternating pi-jumps
        for (int k = 0; k < M; ++k) phi[k] = (k % 2) * M_PI + norm(rng) * 0.6;
    } else if (fam == 3) {
        // Multi-winding W in [-8, 8]
        int W = 1 + (s/8)%8; if (s & 16) W = -W;
        double A = 0.5 + 4.0 * u01(rng), ph0 = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = 2*M_PI*W*(k+0.5)/M + A*std::sin(2*M_PI*(k+0.5)/M + ph0);
    } else if (fam == 4) {
        // Symmetric / antisymmetric
        int half = (M + 1) / 2; bool anti = (s & 16) != 0; double sh = u_ang(rng);
        for (int k = 0; k < half; ++k) phi[k] = u_ang(rng);
        for (int k = half; k < M; ++k) phi[k] = anti ? (-phi[M-1-k] + sh) : (phi[M-1-k] + sh);
    } else if (fam == 5) {
        // Random blocks
        int B = std::min(M, 4 + (s/8)%16);
        std::vector<double> v(B); for (auto& z : v) z = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = v[(k*B)/M];
    } else if (fam == 6) {
        // Random walk with large jumps
        phi[0] = 0;
        for (int k = 1; k < M; ++k) phi[k] = phi[k-1] + norm(rng)*1.2;
    } else {
        // 3-lobe / 2-lobe composite
        int L = 2 + (s/8)%3;
        int sz = std::max(1, M/L);
        std::vector<double> b(sz); for (auto& z : b) z = u_ang(rng);
        std::vector<double> off(L); for (auto& o : off) o = u_ang(rng);
        for (int k = 0; k < M; ++k) phi[k] = b[k % sz] + off[std::min(L-1, k/sz)];
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "--cz-curve") {
        // Fixed CZ manifold curve: min ||D|| over exact CZ gates at each T
        int M = std::atoi(argv[2]);
        int n_starts = std::atoi(argv[3]);
        int seed_base = std::atoi(argv[4]);
        std::vector<double> Ts = {8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 13.8, 14.0, 14.15, 14.25, 14.30, 14.33, 14.35};
        for (double T : Ts) {
            double best_d2 = 1e9, best_g2 = 1e9;
            int best_s = -1, hits = 0;
            std::mutex mtx;
            #pragma omp parallel for schedule(dynamic)
            for (int s = 0; s < n_starts; ++s) {
                std::mt19937_64 rng(seed_base + s * 100003ULL + (int)(T * 1000));
                std::vector<double> phi, s_dt(M, std::sqrt(T / M));
                init_diverse(rng, s, M, T, phi);
                // Stage 1: exact CZ gate
                double gobj = weighted_lm_gen(phi, s_dt, false, 1.0, 0.0, 80, 1e-24);
                if (gobj > 1e-12) continue;
                // Stage 2: minimize deriv2 with huge weight on gate2
                weighted_lm_gen(phi, s_dt, false, 1e6, 1.0, 160, 1e-26);
                // Stage 3: project back cleanly to gate2 < 1e-16 (if not already zero)
                std::vector<double> dt(M, T / M);
                EvalResult ev = eval_all(phi, dt, false);
                if (ev.deriv2 < 1e-3) {
                    weighted_lm_gen(phi, s_dt, false, 1.0, 1.0, 120, 1e-28);
                    ev = eval_all(phi, dt, false);
                } else if (ev.gate2 > 1e-12) {
                    weighted_lm_gen(phi, s_dt, false, 1.0, 0.0, 20, 1e-24);
                    ev = eval_all(phi, dt, false);
                }
                if (ev.gate2 < 1e-10) {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (ev.norm2 < 1e-20) hits++;
                    if (ev.deriv2 < best_d2) { best_d2 = ev.deriv2; best_g2 = ev.gate2; best_s = s; }
                }
            }
            std::printf("T=%6.2f | hits=%4d/%d | min ||D|| = %.6e (gate2=%.2e, seed=%d fam=%d)\n",
                        T, hits, n_starts, std::sqrt(best_d2), best_g2, best_s, best_s>=0 ? best_s%8 : -1);
            std::fflush(stdout);
        }
        return 0;
    }

    if (mode == "--alm-vardt") {
        // Free-T ALM with variable segment durations dt_k = s_k^2!
        // --alm-vardt <K> <n_starts> <out_file> <seed>
        int K = std::atoi(argv[2]);
        int n_starts = std::atoi(argv[3]);
        std::string out_file = argv[4];
        int seed_base = std::atoi(argv[5]);
        std::printf("Variable-dt Free-T ALM: K=%d, starts=%d, threads=%d\n", K, n_starts, omp_get_max_threads());
        std::fflush(stdout);

        double best_T = 1e9;
        std::vector<double> all_T;
        std::mutex mtx;
        std::atomic<int> solved{0};

        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < n_starts; ++s) {
            std::mt19937_64 rng(seed_base + s * 999983ULL);
            std::uniform_real_distribution<double> uT(8.0, 20.0), u01(0.2, 1.0);
            double T0 = uT(rng);
            std::vector<double> phi;
            init_diverse(rng, s, K, T0, phi);
            std::vector<double> x(2 * K);
            double wsum = 0;
            std::vector<double> w(K);
            for (int k = 0; k < K; ++k) { w[k] = u01(rng); wsum += w[k]; }
            for (int k = 0; k < K; ++k) {
                x[k] = phi[k];
                x[K + k] = std::sqrt(T0 * w[k] / wsum);
            }

            std::array<double, 14> lam{};
            double rhos[6] = {0.5, 3.0, 20.0, 150.0, 1500.0, 15000.0};
            double wg = 4.0;
            for (int st = 0; st < 6; ++st) {
                double rho = rhos[st];
                auto fg = [&](const std::vector<double>& xv, std::vector<double>& gv) -> double {
                    std::vector<double> pv(K), dt(K);
                    double Tv = 0;
                    for (int k = 0; k < K; ++k) { pv[k] = xv[k]; dt[k] = xv[K+k]*xv[K+k]; Tv += dt[k]; }
                    if (Tv > 45.0) return 1e30;
                    std::vector<double> Jphi, Jdt;
                    EvalResult ev = eval_all(pv, dt, true, &Jphi, &Jdt);
                    double val = Tv;
                    double c[14];
                    for (int i = 0; i < 14; ++i) {
                        double wi = (i < 6) ? wg : 1.0;
                        double ri = wi * ev.r[i];
                        val += lam[i]*ri + 0.5*rho*ri*ri;
                        c[i] = wi * (lam[i] + rho*ri);
                    }
                    gv.assign(2*K, 0.0);
                    for (int k = 0; k < K; ++k) {
                        double gp = 0, gd = 0;
                        for (int i = 0; i < 14; ++i) {
                            gp += c[i] * Jphi[i*K + k];
                            gd += c[i] * Jdt[i*K + k];
                        }
                        gv[k] = gp;
                        gv[K + k] = 2.0 * xv[K + k] * (1.0 + gd);
                    }
                    return val;
                };
                lbfgs_minimize(x, fg, 140, 15, 1e-11);
                std::vector<double> pv(K), dt(K);
                for (int k = 0; k < K; ++k) { pv[k] = x[k]; dt[k] = x[K+k]*x[K+k]; }
                EvalResult ev = eval_all(pv, dt, false);
                for (int i = 0; i < 14; ++i) {
                    double wi = (i < 6) ? wg : 1.0;
                    lam[i] = std::clamp(lam[i] + rho * wi * ev.r[i], -1e5, 1e5);
                }
            }

            // Polish with variable-dt LM
            std::vector<double> pv(K), sv(K);
            for (int k = 0; k < K; ++k) { pv[k] = x[k]; sv[k] = x[K+k]; }
            double n2 = weighted_lm_gen(pv, sv, true, 1.0, 1.0, 150, 1e-26);
            if (n2 < 1e-20) {
                std::vector<double> dt(K);
                double T = 0; for (int k = 0; k < K; ++k) { dt[k] = sv[k]*sv[k]; T += dt[k]; }
                solved++;
                std::lock_guard<std::mutex> lk(mtx);
                all_T.push_back(T);
                if (T < best_T) {
                    best_T = T;
                    EvalResult ev = eval_all(pv, dt, false);
                    std::printf("  [VARDT K=%d seed=%d fam=%d] NEW BEST T=%.8f | se2=%.2e d=%.2e\n",
                                K, s, s%8, best_T, ev.state_err2, ev.deriv_norm);
                    std::fflush(stdout);
                    save_vardt(out_file, pv, dt);
                }
            }
        }
        std::sort(all_T.begin(), all_T.end());
        std::printf("Variable-dt K=%d done: solved=%d/%d. Top clusters:\n", K, solved.load(), n_starts);
        int shown = 0;
        for (size_t i = 0; i < all_T.size(); ) {
            size_t j = i;
            while (j < all_T.size() && all_T[j] - all_T[i] < 0.02) ++j;
            if (shown < 20) { std::printf("  T=%.6f .. %.6f (n=%zu)\n", all_T[i], all_T[j-1], j-i); shown++; }
            i = j;
        }
        return 0;
    }

    if (mode == "--pmp-scan") {
        // Shoot N random Pontryagin costates on [Tmin, Tmax], then refine top candidates!
        // --pmp-scan <Nshots> <Tmax> <seed>
        int Nshots = std::atoi(argv[2]);
        double Tmax = std::atof(argv[3]);
        int seed_base = std::atoi(argv[4]);
        std::printf("Pontryagin Shooting Scan: shots=%d, T in [7.5, %.2f], threads=%d\n",
                    Nshots, Tmax, omp_get_max_threads());
        std::fflush(stdout);

        struct Cand { double n2, t, g2, d2; std::array<double, 16> lam; };
        std::vector<Cand> top;
        std::mutex mtx;

        #pragma omp parallel
        {
            std::vector<Cand> local_top;
            int tid = omp_get_thread_num();
            std::mt19937_64 rng(seed_base + tid * 10000019ULL);
            std::normal_distribution<double> nd(0.0, 1.0);
            #pragma omp for schedule(static)
            for (int i = 0; i < Nshots; ++i) {
                std::array<double, 16> lam;
                double nm = 0;
                // Mix of isotropic & heavy-tailed / sparse costates
                int kind = i % 4;
                for (int j = 0; j < 16; ++j) {
                    double v = nd(rng);
                    if (kind == 1 && (j >= 4 && j < 8 || j >= 12)) v *= 0.2;
                    if (kind == 2 && (j < 4 || (j >= 8 && j < 12))) v *= 0.2;
                    if (kind == 3) v = v / (std::abs(nd(rng)) + 0.1);
                    lam[j] = v; nm += v*v;
                }
                nm = std::sqrt(nm);
                for (int j = 0; j < 16; ++j) lam[j] /= nm;
                double bn2, bt, bg2, bd2;
                pmp_shoot(lam.data(), Tmax, 7.5, 220, bn2, bt, bg2, bd2);
                if (bn2 < 0.8) {
                    local_top.push_back({bn2, bt, bg2, bd2, lam});
                    if (local_top.size() > 60) {
                        std::sort(local_top.begin(), local_top.end(), [](auto& a, auto& b){ return a.n2 < b.n2; });
                        local_top.resize(30);
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mtx);
            for (auto& c : local_top) top.push_back(c);
        }
        std::sort(top.begin(), top.end(), [](auto& a, auto& b){ return a.n2 < b.n2; });
        if (top.size() > 400) top.resize(400);
        std::printf("Scan done. Top 10 raw PMP shots (T <= %.2f):\n", Tmax);
        for (int i = 0; i < std::min(10, (int)top.size()); ++i) {
            std::printf("  #%2d: T=%.4f n2=%.4e (g2=%.3e d2=%.3e)\n",
                        i+1, top[i].t, top[i].n2, top[i].g2, top[i].d2);
        }
        std::fflush(stdout);

        // Optimize each of top 400 PMP candidates via finite-diff LM / Nelder-Mead in 17D (lam[16], T)
        // Actually even faster: extract phi(t) on M=128 segments from PMP and feed into exact weighted LM + ALM!
        double best_T = 1e9;
        int hits = 0;
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)top.size(); ++i) {
            std::vector<double> phi;
            double bn2, bt, bg2, bd2;
            int M = 128;
            pmp_shoot(top[i].lam.data(), top[i].t, top[i].t * 0.99, M, bn2, bt, bg2, bd2, &phi);
            std::vector<double> s_dt(M, std::sqrt(top[i].t / M));
            double n2 = weighted_lm_gen(phi, s_dt, false, 4.0, 1.0, 180, 1e-26);
            if (n2 < 1e-18) {
                std::lock_guard<std::mutex> lk(mtx);
                hits++;
                if (top[i].t < best_T) {
                    best_T = top[i].t;
                    std::printf("  [PMP HIT #%d] T=%.8f n2=%.2e\n", i, top[i].t, n2);
                    std::fflush(stdout);
                    std::vector<double> dt(M, top[i].t / M);
                    save_vardt("pmp_hit.txt", phi, dt);
                }
            }
        }
        std::printf("PMP polish hits (T <= %.2f): %d/%zu, best_T=%.8f\n", Tmax, hits, top.size(), best_T);
        return 0;
    }

    return 1;
}
