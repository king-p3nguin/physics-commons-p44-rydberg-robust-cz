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
#include <mutex>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

using cd = std::complex<double>;
static const double SQRT2 = std::sqrt(2.0);

struct PMPState {
    cd v1[4], v2[4];
    cd l1[4], l2[4];
};

inline cd pmp_switching(const PMPState& s) {
    auto term = [](const cd v[4], const cd l[4], double alpha) -> cd {
        cd z = l[0]*std::conj(v[1]) + l[2]*std::conj(v[3] + v[1])
             - std::conj(l[1])*v[0] - std::conj(l[3])*(v[2] + v[0]);
        return cd(0.0, 0.5 * alpha) * z;
    };
    return term(s.v1, s.l1, 1.0) + term(s.v2, s.l2, SQRT2);
}

inline void pmp_rhs(const PMPState& s, PMPState& ds) {
    cd S = pmp_switching(s);
    double nS = std::abs(S);
    cd om = (nS > 1e-15) ? (S / nS) : cd(1.0, 0.0);
    cd omc = std::conj(om);
    auto f = [&](const cd v[4], const cd l[4], cd dv[4], cd dl[4], double a) {
        cd c1 = cd(0.0, -0.5 * a) * om;
        cd c2 = cd(0.0, -0.5 * a) * omc;
        dv[0] = c1 * v[1];
        dv[1] = c2 * v[0];
        dv[2] = c1 * (v[3] + v[1]);
        dv[3] = c2 * (v[2] + v[0]);
        dl[2] = c1 * l[3];
        dl[3] = c2 * l[2];
        dl[0] = c1 * (l[1] + l[3]);
        dl[1] = c2 * (l[0] + l[2]);
    };
    f(s.v1, s.l1, ds.v1, ds.l1, 1.0);
    f(s.v2, s.l2, ds.v2, ds.l2, SQRT2);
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

inline double compute_S0_abs(const double nu[11]) {
    // S(T) = (i/2)*(-(nu0 - i nu1) - (nu6 - i nu7)) + (i*sqrt2/2)*((nu2 - i nu3) + (nu9 - i nu10))
    cd a = -cd(nu[0] + nu[6], -(nu[1] + nu[7]));
    cd b =  cd(nu[2] + nu[9], -(nu[3] + nu[10]));
    cd S = cd(0, 0.5) * a + cd(0, 0.5 * SQRT2) * b;
    return std::abs(S);
}

struct BackEval {
    std::array<double, 14> r;
    double norm2, gate2, deriv2;
    double min_S, max_S, S0;
    double max_dphi;
};

BackEval eval_backward(const double x[12], int base_N, std::vector<double>* out_phi = nullptr) {
    double nu[11];
    double nrm = 0;
    for (int i = 0; i < 11; ++i) { nu[i] = x[i]; nrm += nu[i]*nu[i]; }
    nrm = std::sqrt(std::max(nrm, 1e-30));
    for (int i = 0; i < 11; ++i) nu[i] /= nrm;
    double T = x[11];
    double S0 = compute_S0_abs(nu);

    // Adaptive step count based on S0 so fast-rotating small-|S| trajectories stay accurate!
    int Nsteps = base_N;
    if (S0 < 0.15) Nsteps = std::min(1024, (int)(base_N * (0.15 / std::max(S0, 0.03))));

    PMPState s{};
    s.v1[0] = cd(1, 0);
    s.v2[0] = cd(-1, 0);
    s.l1[0] = cd(0, -2.0 * nu[4]);
    s.l1[1] = cd(nu[0], nu[1]);
    s.l1[2] = cd(0, nu[5]);
    s.l1[3] = cd(nu[6], nu[7]);
    s.l2[0] = cd(0, -nu[4]);
    s.l2[1] = cd(nu[2], nu[3]);
    s.l2[2] = cd(0, -nu[8]);
    s.l2[3] = cd(nu[9], nu[10]);

    double h = -T / Nsteps;
    double minS = 1e9, maxS = 0.0, max_dp = 0.0;
    double prev_arg = 0.0;
    bool has_prev = false;
    if (out_phi) out_phi->resize(Nsteps);

    for (int step = 0; step < Nsteps; ++step) {
        cd Sv = pmp_switching(s);
        double aS = std::abs(Sv);
        if (aS < minS) minS = aS;
        if (aS > maxS) maxS = aS;
        double argS = std::arg(Sv);
        if (has_prev) {
            double dp = std::abs(std::remainder(argS - prev_arg, 2.0 * M_PI));
            if (dp > max_dp) max_dp = dp;
        }
        prev_arg = argS; has_prev = true;

        PMPState k1, k2, k3, k4;
        pmp_rhs(s, k1);
        PMPState smid = pmp_add(s, k1, 0.5*h);
        if (out_phi) (*out_phi)[Nsteps - 1 - step] = std::arg(pmp_switching(smid));
        pmp_rhs(smid, k2);
        pmp_rhs(pmp_add(s, k2, 0.5*h), k3);
        pmp_rhs(pmp_add(s, k3, h), k4);
        for (int i = 0; i < 4; ++i) {
            s.v1[i] += (h/6.0)*(k1.v1[i] + 2.0*k2.v1[i] + 2.0*k3.v1[i] + k4.v1[i]);
            s.v2[i] += (h/6.0)*(k1.v2[i] + 2.0*k2.v2[i] + 2.0*k3.v2[i] + k4.v2[i]);
            s.l1[i] += (h/6.0)*(k1.l1[i] + 2.0*k2.l1[i] + 2.0*k3.l1[i] + k4.l1[i]);
            s.l2[i] += (h/6.0)*(k1.l2[i] + 2.0*k2.l2[i] + 2.0*k3.l2[i] + k4.l2[i]);
        }
    }

    cd cz = s.v2[0] - s.v1[0] * s.v1[0];
    BackEval res;
    res.r = {
        s.v1[1].real(), s.v1[1].imag(),
        s.v2[1].real(), s.v2[1].imag(),
        cz.real(),      cz.imag(),
        s.v1[2].real(), s.v1[2].imag(),
        s.v1[3].real(), s.v1[3].imag(),
        s.v2[2].real(), s.v2[2].imag(),
        s.v2[3].real(), s.v2[3].imag()
    };
    res.gate2 = 0; for (int i = 0; i < 6; ++i) res.gate2 += res.r[i]*res.r[i];
    res.deriv2 = 0; for (int i = 6; i < 14; ++i) res.deriv2 += res.r[i]*res.r[i];
    res.norm2 = res.gate2 + res.deriv2;
    res.min_S = minS; res.max_S = maxS; res.S0 = S0; res.max_dphi = max_dp;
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

double pmp_lm(double x[12], int base_N, double T_lo, double T_hi, int max_iter,
              double w_gate = 2.0, double tol = 1e-22) {
    auto obj = [&](const BackEval& e) { return w_gate * e.gate2 + e.deriv2; };
    auto normalize_nu = [](double v[12]) {
        double n = 0; for (int i = 0; i < 11; ++i) n += v[i]*v[i];
        n = std::sqrt(std::max(n, 1e-30));
        for (int i = 0; i < 11; ++i) v[i] /= n;
    };
    normalize_nu(x);
    BackEval cur = eval_backward(x, base_N);
    double cur_obj = obj(cur);
    double lam = 1e-2;
    double sg = std::sqrt(w_gate);

    for (int it = 0; it < max_iter; ++it) {
        if (cur_obj < tol) break;
        double J[14][12];
        double eps = 1e-7;
        for (int col = 0; col < 12; ++col) {
            double xp[12]; std::memcpy(xp, x, sizeof(xp));
            xp[col] += eps;
            BackEval ep = eval_backward(xp, base_N);
            for (int row = 0; row < 14; ++row) {
                double w = (row < 6) ? sg : 1.0;
                J[row][col] = w * (ep.r[row] - cur.r[row]) / eps;
            }
        }
        double H[12][12] = {}, g[12] = {};
        for (int i = 0; i < 12; ++i) {
            for (int row = 0; row < 14; ++row) {
                double w = (row < 6) ? sg : 1.0;
                g[i] += J[row][i] * (w * cur.r[row]);
            }
            for (int j = i; j < 12; ++j) {
                double s = 0;
                for (int row = 0; row < 14; ++row) s += J[row][i] * J[row][j];
                H[i][j] = H[j][i] = s;
            }
        }
        bool acc = false;
        for (int tr = 0; tr < 10; ++tr) {
            double A[12][12], dx[12];
            for (int i = 0; i < 12; ++i) {
                for (int j = 0; j < 12; ++j) A[i][j] = H[i][j];
                A[i][i] += lam * (1.0 + H[i][i]);
            }
            if (!solveN<12>(A, g, dx)) { lam *= 10.0; continue; }
            double xn[12];
            for (int i = 0; i < 12; ++i) xn[i] = x[i] - dx[i];
            xn[11] = std::clamp(xn[11], T_lo, T_hi);
            normalize_nu(xn);
            BackEval nxt = eval_backward(xn, base_N);
            double no = obj(nxt);
            if (no < cur_obj) {
                std::memcpy(x, xn, sizeof(xn));
                cur = nxt; cur_obj = no;
                lam = std::max(1e-12, lam * 0.3);
                acc = true;
                break;
            } else lam = std::min(1e9, lam * 5.0);
        }
        if (!acc) break;
    }
    return cur_obj;
}

// =========================================================================
// Direct piecewise-constant eval + proper Augmented Lagrangian at FIXED T
// =========================================================================
struct Mat2 { cd a00, a01, a10, a11; };
inline Mat2 mul2(const Mat2& A, const Mat2& B) {
    return { A.a00*B.a00 + A.a01*B.a10, A.a00*B.a01 + A.a01*B.a11,
             A.a10*B.a00 + A.a11*B.a10, A.a10*B.a01 + A.a11*B.a11 };
}
inline Mat2 add2(const Mat2& A, const Mat2& B) {
    return { A.a00+B.a00, A.a01+B.a01, A.a10+B.a10, A.a11+B.a11 };
}
struct Vec4 { cd p0, p1, d0, d1; };
struct EvalPW { std::array<double, 14> r; double gate2, deriv2, norm2; };

void eval_sys_pw(const std::vector<double>& phi, double dt_val, double alpha,
                 bool need_jac, Vec4& fv, std::vector<Vec4>& dv) {
    const int M = (int)phi.size();
    std::vector<Vec4> st(M + 1);
    st[0] = {cd(1,0), cd(0,0), cd(0,0), cd(0,0)};
    double th = 0.5 * alpha * dt_val;
    double c = std::cos(th), s = std::sin(th);
    double gp00 = -th * s;
    std::vector<cd> ep_arr(M);
    for (int k = 0; k < M; ++k) {
        cd ep(std::cos(phi[k]), std::sin(phi[k]));
        ep_arr[k] = ep;
        cd epc = std::conj(ep);
        cd g01 = cd(0,-1)*ep*s, g10 = cd(0,-1)*epc*s;
        cd gp01 = cd(0,-1)*ep*(th*c), gp10 = cd(0,-1)*epc*(th*c);
        const Vec4& v = st[k]; Vec4& vn = st[k+1];
        vn.p0 = c*v.p0 + g01*v.p1;
        vn.p1 = g10*v.p0 + c*v.p1;
        vn.d0 = c*v.d0 + g01*v.d1 + gp00*v.p0 + gp01*v.p1;
        vn.d1 = g10*v.d0 + c*v.d1 + gp10*v.p0 + gp00*v.p1;
    }
    fv = st[M];
    if (!need_jac) return;
    dv.resize(M);
    Mat2 P = {cd(1,0), cd(0,0), cd(0,0), cd(1,0)};
    Mat2 Q = {cd(0,0), cd(0,0), cd(0,0), cd(0,0)};
    for (int k = M - 1; k >= 0; --k) {
        cd ep = ep_arr[k], epc = std::conj(ep);
        const Vec4& v = st[k];
        cd dp0 = ep*s*v.p1, dp1 = -epc*s*v.p0;
        cd dd0 = ep*s*v.d1 + ep*(th*c)*v.p1;
        cd dd1 = -epc*s*v.d0 - epc*(th*c)*v.p0;
        dv[k] = {
            P.a00*dp0 + P.a01*dp1, P.a10*dp0 + P.a11*dp1,
            Q.a00*dp0 + Q.a01*dp1 + P.a00*dd0 + P.a01*dd1,
            Q.a10*dp0 + Q.a11*dp1 + P.a10*dd0 + P.a11*dd1
        };
        Mat2 G = {cd(c,0), cd(0,-1)*ep*s, cd(0,-1)*epc*s, cd(c,0)};
        Mat2 Gp = {cd(gp00,0), cd(0,-1)*ep*(th*c), cd(0,-1)*epc*(th*c), cd(gp00,0)};
        Q = add2(mul2(Q, G), mul2(P, Gp));
        P = mul2(P, G);
    }
}

EvalPW eval_pw(const std::vector<double>& phi, double T, bool need_jac, std::vector<double>* J = nullptr) {
    const int M = (int)phi.size();
    double dt = T / M;
    Vec4 v1, v2; std::vector<Vec4> dv1, dv2;
    eval_sys_pw(phi, dt, 1.0, need_jac, v1, dv1);
    eval_sys_pw(phi, dt, SQRT2, need_jac, v2, dv2);
    cd cz = v2.p0 + v1.p0*v1.p0;
    EvalPW res;
    res.r = {
        v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
        v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
        v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag()
    };
    res.gate2 = 0; for (int i = 0; i < 6; ++i) res.gate2 += res.r[i]*res.r[i];
    res.deriv2 = 0; for (int i = 6; i < 14; ++i) res.deriv2 += res.r[i]*res.r[i];
    res.norm2 = res.gate2 + res.deriv2;
    if (need_jac && J) {
        J->resize(14 * M);
        for (int k = 0; k < M; ++k) {
            const Vec4 &g1 = dv1[k], &g2 = dv2[k];
            cd dcz = g2.p0 + 2.0*v1.p0*g1.p0;
            double col[14] = {
                g1.p1.real(), g1.p1.imag(), g2.p1.real(), g2.p1.imag(), dcz.real(), dcz.imag(),
                g1.d0.real(), g1.d0.imag(), g1.d1.real(), g1.d1.imag(),
                g2.d0.real(), g2.d0.imag(), g2.d1.real(), g2.d1.imag()
            };
            for (int i = 0; i < 14; ++i) (*J)[i*M + k] = col[i];
        }
    }
    return res;
}

template <typename Func>
double lbfgs(std::vector<double>& x, Func&& fg, int max_iter, int hist = 15, double gtol = 1e-11) {
    const int n = (int)x.size();
    std::vector<double> g(n), xn(n), gn(n), q(n), d(n);
    std::vector<std::vector<double>> sl, yl; std::vector<double> rl;
    double f = fg(x, g);
    for (int it = 0; it < max_iter; ++it) {
        double gn2 = 0; for (double v : g) gn2 += v*v;
        if (std::sqrt(gn2) < gtol) break;
        q = g; int m = (int)sl.size(); std::vector<double> al(m);
        for (int i = m-1; i >= 0; --i) {
            double dot = 0; for (int j = 0; j < n; ++j) dot += sl[i][j]*q[j];
            al[i] = rl[i]*dot;
            for (int j = 0; j < n; ++j) q[j] -= al[i]*yl[i][j];
        }
        double gam = 1.0;
        if (m > 0) {
            double sy = 0, yy = 0;
            for (int j = 0; j < n; ++j) { sy += sl.back()[j]*yl.back()[j]; yy += yl.back()[j]*yl.back()[j]; }
            if (yy > 1e-30) gam = sy / yy;
        }
        for (int j = 0; j < n; ++j) d[j] = -gam * q[j];
        for (int i = 0; i < m; ++i) {
            double dot = 0; for (int j = 0; j < n; ++j) dot += yl[i][j]*d[j];
            double be = rl[i]*dot;
            for (int j = 0; j < n; ++j) d[j] += sl[i][j]*(al[i]-be);
        }
        double dg = 0; for (int j = 0; j < n; ++j) dg += d[j]*g[j];
        if (dg >= 0) { sl.clear(); yl.clear(); rl.clear(); for (int j = 0; j < n; ++j) d[j] = -g[j]; dg = -gn2; }
        double step = 1.0, fn = f; bool ok = false;
        for (int ls = 0; ls < 22; ++ls) {
            for (int j = 0; j < n; ++j) xn[j] = x[j] + step*d[j];
            fn = fg(xn, gn);
            if (std::isfinite(fn) && fn <= f + 1e-4*step*dg) { ok = true; break; }
            step *= 0.5;
        }
        if (!ok) { if (m > 0) { sl.clear(); yl.clear(); rl.clear(); continue; } break; }
        std::vector<double> sk(n), yk(n); double sy = 0;
        for (int j = 0; j < n; ++j) { sk[j] = xn[j]-x[j]; yk[j] = gn[j]-g[j]; sy += sk[j]*yk[j]; }
        x.swap(xn); g.swap(gn); f = fn;
        if (sy > 1e-24) {
            if ((int)sl.size() >= hist) { sl.erase(sl.begin()); yl.erase(yl.begin()); rl.erase(rl.begin()); }
            sl.push_back(std::move(sk)); yl.push_back(std::move(yk)); rl.push_back(1.0/sy);
        }
    }
    return f;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "--clamped-pmp") {
        // --clamped-pmp <n_starts> <T_lo> <T_hi> <seed>
        int n_starts = std::atoi(argv[2]);
        double T_lo = std::atof(argv[3]);
        double T_hi = std::atof(argv[4]);
        int seed_base = std::atoi(argv[5]);
        std::printf("Clamped 12D Backward PMP (incl. small-|S|): starts=%d, T in [%.2f, %.2f], threads=%d\n",
                    n_starts, T_lo, T_hi, omp_get_max_threads());
        std::fflush(stdout);

        struct Rec { double norm2, gate2, deriv2, T, S0, max_dp; int seed, kind; };
        std::vector<Rec> bests;
        std::mutex mtx;
        std::atomic<int> hits{0};

        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < n_starts; ++s) {
            std::mt19937_64 rng(seed_base + s * 1000039ULL);
            std::normal_distribution<double> nd(0.0, 1.0);
            std::uniform_real_distribution<double> uT(T_lo, T_hi), u01(0.0, 1.0);

            double x[12];
            int kind = s % 3; // 0: isotropic, 1: small-|S|, 2: very-small-|S|
            for (int i = 0; i < 11; ++i) x[i] = nd(rng);
            if (kind >= 1) {
                // Project onto near-zero S(T): (nu0+nu6) ~= sqrt2*(nu2+nu9) and (nu1+nu7) ~= sqrt2*(nu3+nu10)
                double eps_s = (kind == 1) ? (0.03 + 0.15*u01(rng)) : (0.005 + 0.03*u01(rng));
                x[0] = SQRT2*(x[2] + x[9]) - x[6] + eps_s * nd(rng);
                x[1] = SQRT2*(x[3] + x[10]) - x[7] + eps_s * nd(rng);
            }
            double nrm = 0; for (int i = 0; i < 11; ++i) nrm += x[i]*x[i];
            nrm = std::sqrt(nrm);
            for (int i = 0; i < 11; ++i) x[i] /= nrm;
            x[11] = uT(rng);

            double obj = pmp_lm(x, 256, T_lo, T_hi, 70, 2.0, 1e-18);
            if (obj < 1e-3) {
                obj = pmp_lm(x, 512, T_lo, T_hi, 60, 1.0, 1e-24);
            }
            BackEval ev = eval_backward(x, 512);
            if (ev.norm2 < 1e-10) {
                // Verify at higher resolution!
                pmp_lm(x, 1024, T_lo, T_hi, 40, 1.0, 1e-26);
                ev = eval_backward(x, 2048);
                if (ev.norm2 < 1e-12) {
                    hits++;
                    std::lock_guard<std::mutex> lk(mtx);
                    std::printf("  !!! HIT BELOW %.2f: seed=%d kind=%d T=%.10f n2=%.2e S0=%.5f max_dp=%.4f !!!\n",
                                T_hi, s, kind, x[11], ev.norm2, ev.S0, ev.max_dphi);
                    std::fflush(stdout);
                    std::vector<double> phi;
                    eval_backward(x, 1024, &phi);
                    std::ofstream f("pmp_sub1430.txt");
                    f << std::setprecision(17) << x[11] << " " << phi.size() << "\n";
                    for (double p : phi) f << p << "\n";
                }
            }
            if (ev.norm2 < 0.05) {
                std::lock_guard<std::mutex> lk(mtx);
                bests.push_back({ev.norm2, ev.gate2, ev.deriv2, x[11], ev.S0, ev.max_dphi, s, kind});
                if (bests.size() > 200) {
                    std::sort(bests.begin(), bests.end(), [](auto& a, auto& b){ return a.norm2 < b.norm2; });
                    bests.resize(40);
                }
            }
        }
        std::sort(bests.begin(), bests.end(), [](auto& a, auto& b){ return a.norm2 < b.norm2; });
        std::printf("Clamped PMP done: hits=%d/%d. Top 15 closest extremals in [%.2f, %.2f]:\n",
                    hits.load(), n_starts, T_lo, T_hi);
        for (int i = 0; i < std::min(15, (int)bests.size()); ++i) {
            auto& b = bests[i];
            std::printf("  #%2d: T=%8.5f n2=%.4e (g2=%.2e d2=%.2e) |S|=%.5f max_dp=%.4f (seed=%d k=%d)\n",
                        i+1, b.T, b.norm2, b.gate2, b.deriv2, b.S0, b.max_dp, b.seed, b.kind);
        }
        return 0;
    }

    if (mode == "--cz-alm") {
        // Proper ALM minimization of deriv2 s.t. gate2 == 0 at each fixed T (M=128)
        // --cz-alm <M> <n_starts> <seed>
        int M = std::atoi(argv[2]);
        int n_starts = std::atoi(argv[3]);
        int seed_base = std::atoi(argv[4]);
        std::vector<double> Ts = {8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 13.8, 14.0, 14.1, 14.2, 14.25, 14.30, 14.315, 14.325};
        std::printf("Exact ALM min ||D|| on CZ manifold: M=%d, starts=%d per T\n", M, n_starts);
        for (double T : Ts) {
            double best_d2 = 1e9, best_g2 = 1e9;
            int hits = 0, best_s = -1;
            std::vector<double> best_phi;
            std::mutex mtx;
            #pragma omp parallel for schedule(dynamic)
            for (int s = 0; s < n_starts; ++s) {
                std::mt19937_64 rng(seed_base + s*100003ULL + (int)(T*1000));
                std::uniform_real_distribution<double> ua(-M_PI, M_PI), u01(0, 1);
                std::normal_distribution<double> nd(0, 1);
                std::vector<double> phi(M, 0.0);
                int fam = s % 6;
                if (fam == 0) {
                    double det = (u01(rng)*2-1)*6.0;
                    for (int k = 0; k < M; ++k) phi[k] = det*T*(k+0.5)/M;
                    for (int m = 1; m <= 6; ++m) {
                        double a = nd(rng)*2.0/m, b = nd(rng)*2.0/m;
                        for (int k = 0; k < M; ++k) phi[k] += a*std::cos(2*M_PI*m*k/M) + b*std::sin(2*M_PI*m*k/M);
                    }
                } else if (fam == 1) {
                    int B = 4 + (s/6)%20;
                    std::vector<double> v(B); for (auto& z : v) z = ua(rng);
                    for (int k = 0; k < M; ++k) phi[k] = v[(k*B)/M];
                } else if (fam == 2) {
                    int B = 5 + (s/6)%16;
                    std::vector<double> cuts(B-1); for (auto& c : cuts) c = u01(rng);
                    std::sort(cuts.begin(), cuts.end());
                    for (int k = 0; k < M; ++k) {
                        int idx = (int)(std::lower_bound(cuts.begin(), cuts.end(), (k+0.5)/M) - cuts.begin());
                        phi[k] = (idx % 2) * M_PI + nd(rng)*0.2;
                    }
                } else if (fam == 3) {
                    int W = 1 + (s/6)%10; if (s & 8) W = -W;
                    double A = 3.0*u01(rng), p0 = ua(rng);
                    for (int k = 0; k < M; ++k) phi[k] = 2*M_PI*W*(k+0.5)/M + A*std::sin(4*M_PI*(k+0.5)/M + p0);
                } else if (fam == 4) {
                    for (int k = 0; k < M; ++k) phi[k] = ua(rng);
                } else {
                    int half = M/2; bool anti = (s & 8) != 0; double sh = ua(rng);
                    for (int k = 0; k < half; ++k) phi[k] = ua(rng);
                    for (int k = half; k < M; ++k) phi[k] = anti ? (-phi[M-1-k]+sh) : (phi[M-1-k]+sh);
                }

                // ALM for min deriv2 s.t. gate_r = 0:
                std::array<double, 6> lam{};
                double rhos[5] = {5.0, 50.0, 500.0, 5000.0, 50000.0};
                for (int st = 0; st < 5; ++st) {
                    double rho = rhos[st];
                    auto fg = [&](const std::vector<double>& pv, std::vector<double>& gv) -> double {
                        std::vector<double> J;
                        EvalPW ev = eval_pw(pv, T, true, &J);
                        double val = ev.deriv2;
                        double c[14];
                        for (int i = 0; i < 6; ++i) {
                            val += lam[i]*ev.r[i] + 0.5*rho*ev.r[i]*ev.r[i];
                            c[i] = lam[i] + rho*ev.r[i];
                        }
                        for (int i = 6; i < 14; ++i) c[i] = 2.0 * ev.r[i];
                        gv.assign(M, 0.0);
                        for (int k = 0; k < M; ++k) {
                            double g = 0;
                            for (int i = 0; i < 14; ++i) g += c[i]*J[i*M + k];
                            gv[k] = g;
                        }
                        return val;
                    };
                    lbfgs(phi, fg, 120, 15, 1e-11);
                    EvalPW ev = eval_pw(phi, T, false);
                    for (int i = 0; i < 6; ++i) lam[i] = std::clamp(lam[i] + rho*ev.r[i], -1e6, 1e6);
                }
                EvalPW ev = eval_pw(phi, T, false);
                if (ev.gate2 < 1e-10) {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (ev.norm2 < 1e-12) hits++;
                    if (ev.deriv2 < best_d2) { best_d2 = ev.deriv2; best_g2 = ev.gate2; best_s = s; best_phi = phi; }
                }
            }
            std::printf("T=%7.3f | hits=%3d/%d | min ||D|| = %.8e (gate2=%.2e, seed=%d fam=%d)\n",
                        T, hits, n_starts, std::sqrt(best_d2), best_g2, best_s, best_s>=0 ? best_s%6 : -1);
            std::fflush(stdout);
            if (T < 14.318 && hits > 0) {
                char fn[256];
                std::snprintf(fn, sizeof(fn), "czalm_hit_%.3f.txt", T);
                std::ofstream f(fn); f << std::setprecision(17) << T << " " << M << "\n";
                for (double p : best_phi) f << p << "\n";
            }
        }
        return 0;
    }

    return 1;
}
