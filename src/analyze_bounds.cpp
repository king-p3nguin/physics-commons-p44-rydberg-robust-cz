#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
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

void eval_sys(const std::vector<double>& phi, double dt, double alpha,
              bool need_jac, Vec4& fv, std::vector<Vec4>& dv_p, std::vector<Vec4>& dv_t) {
    const int M = (int)phi.size();
    std::vector<Vec4> st(M + 1);
    st[0] = {cd(1,0), cd(0,0), cd(0,0), cd(0,0)};
    double th = 0.5*alpha*dt, c = std::cos(th), s = std::sin(th), gp00 = -th*s;
    std::vector<cd> ep_arr(M);
    for (int k = 0; k < M; ++k) {
        cd ep(std::cos(phi[k]), std::sin(phi[k])); ep_arr[k] = ep; cd epc = std::conj(ep);
        cd g01 = cd(0,-1)*ep*s, g10 = cd(0,-1)*epc*s;
        cd gp01 = cd(0,-1)*ep*(th*c), gp10 = cd(0,-1)*epc*(th*c);
        const Vec4& v = st[k]; Vec4& vn = st[k+1];
        vn.p0 = c*v.p0 + g01*v.p1; vn.p1 = g10*v.p0 + c*v.p1;
        vn.d0 = c*v.d0 + g01*v.d1 + gp00*v.p0 + gp01*v.p1;
        vn.d1 = g10*v.d0 + c*v.d1 + gp10*v.p0 + gp00*v.p1;
    }
    fv = st[M];
    if (!need_jac) return;
    dv_p.resize(M); dv_t.resize(M);
    Mat2 P = {cd(1,0), cd(0,0), cd(0,0), cd(1,0)}, Q = {cd(0,0), cd(0,0), cd(0,0), cd(0,0)};
    double fac = 0.5*alpha, dg00 = -s, dgp00 = -s - th*c, a_off = c - th*s;
    for (int k = M-1; k >= 0; --k) {
        cd ep = ep_arr[k], epc = std::conj(ep);
        const Vec4& v = st[k];
        {
            cd dp0 = ep*s*v.p1, dp1 = -epc*s*v.p0;
            cd dd0 = ep*s*v.d1 + ep*(th*c)*v.p1, dd1 = -epc*s*v.d0 - epc*(th*c)*v.p0;
            dv_p[k] = { P.a00*dp0+P.a01*dp1, P.a10*dp0+P.a11*dp1,
                        Q.a00*dp0+Q.a01*dp1+P.a00*dd0+P.a01*dd1,
                        Q.a10*dp0+Q.a11*dp1+P.a10*dd0+P.a11*dd1 };
        }
        {
            cd dg01 = cd(0,-1)*ep*c, dg10 = cd(0,-1)*epc*c;
            cd dgp01 = cd(0,-1)*ep*a_off, dgp10 = cd(0,-1)*epc*a_off;
            cd dp0 = fac*(dg00*v.p0 + dg01*v.p1), dp1 = fac*(dg10*v.p0 + dg00*v.p1);
            cd dd0 = fac*(dg00*v.d0 + dg01*v.d1 + dgp00*v.p0 + dgp01*v.p1);
            cd dd1 = fac*(dg10*v.d0 + dg00*v.d1 + dgp10*v.p0 + dgp00*v.p1);
            dv_t[k] = { P.a00*dp0+P.a01*dp1, P.a10*dp0+P.a11*dp1,
                        Q.a00*dp0+Q.a01*dp1+P.a00*dd0+P.a01*dd1,
                        Q.a10*dp0+Q.a11*dp1+P.a10*dd0+P.a11*dd1 };
        }
        Mat2 G = {cd(c,0), cd(0,-1)*ep*s, cd(0,-1)*epc*s, cd(c,0)};
        Mat2 Gp = {cd(gp00,0), cd(0,-1)*ep*(th*c), cd(0,-1)*epc*(th*c), cd(gp00,0)};
        Q = add2(mul2(Q, G), mul2(P, Gp)); P = mul2(P, G);
    }
}

// Evaluate masked residuals (up to 14) with weights mask[14]
// Special mode: if mask_cz_deriv_only = true, replace d10, d20 with single Im(conj(v2.p0)*v2.d0 - 2*conj(v1.p0)*v1.d0)
template <typename Func>
double lbfgs(std::vector<double>& x, Func&& fg, int max_iter, int hist = 15, double gtol = 1e-10) {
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

double solve_subset(const std::string& label, const std::array<double, 14>& wmask,
                    bool cz_phase_deriv_only, int M, int n_starts) {
    double best_T = 1e9;
    int solved = 0;
    std::mutex mtx;
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < n_starts; ++s) {
        std::mt19937_64 rng(12345 + s * 7919ULL);
        std::uniform_real_distribution<double> ua(-M_PI, M_PI), uT(7.5, 18.0);
        std::vector<double> x(M + 1);
        for (int k = 0; k < M; ++k) x[k] = ua(rng);
        x[M] = uT(rng);
        std::array<double, 15> lam{};
        double rhos[5] = {1.0, 10.0, 100.0, 1000.0, 10000.0};
        for (int st = 0; st < 5; ++st) {
            double rho = rhos[st];
            auto fg = [&](const std::vector<double>& xv, std::vector<double>& gv) -> double {
                double T = xv[M];
                if (T < 1.0 || T > 35.0) return 1e30;
                std::vector<double> pv(xv.begin(), xv.begin() + M);
                Vec4 v1, v2; std::vector<Vec4> dp1, dt1, dp2, dt2;
                eval_sys(pv, T/M, 1.0, true, v1, dp1, dt1);
                eval_sys(pv, T/M, SQRT2, true, v2, dp2, dt2);
                cd cz = v2.p0 + v1.p0*v1.p0;
                // CZ phase derivative: d(cz)/de = v2.d0 + 2*v1.p0*v1.d0
                cd dcz_e = v2.d0 + 2.0*v1.p0*v1.d0;
                double r[15] = {
                    v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
                    v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
                    v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag(),
                    cz_phase_deriv_only ? (std::conj(v2.p0)*v2.d0 - 2.0*std::conj(v1.p0)*v1.d0).imag() : 0.0
                };
                double wm[15];
                for (int i = 0; i < 14; ++i) wm[i] = wmask[i];
                wm[14] = cz_phase_deriv_only ? 1.0 : 0.0;

                double val = T;
                double c[15];
                for (int i = 0; i < 15; ++i) {
                    double ri = wm[i] * r[i];
                    val += lam[i]*ri + 0.5*rho*ri*ri;
                    c[i] = wm[i] * (lam[i] + rho*ri);
                }
                gv.assign(M + 1, 0.0);
                double gT = 1.0;
                for (int k = 0; k < M; ++k) {
                    auto deriv_col = [&](const Vec4& g1, const Vec4& g2, double out[15]) {
                        cd dcz = g2.p0 + 2.0*v1.p0*g1.p0;
                        out[0]=g1.p1.real(); out[1]=g1.p1.imag(); out[2]=g2.p1.real(); out[3]=g2.p1.imag();
                        out[4]=dcz.real(); out[5]=dcz.imag();
                        out[6]=g1.d0.real(); out[7]=g1.d0.imag(); out[8]=g1.d1.real(); out[9]=g1.d1.imag();
                        out[10]=g2.d0.real(); out[11]=g2.d0.imag(); out[12]=g2.d1.real(); out[13]=g2.d1.imag();
                        if (cz_phase_deriv_only) {
                            cd q = std::conj(g2.p0)*v2.d0 + std::conj(v2.p0)*g2.d0
                                 - 2.0*(std::conj(g1.p0)*v1.d0 + std::conj(v1.p0)*g1.d0);
                            out[14] = q.imag();
                        } else out[14] = 0.0;
                    };
                    double cp[15], ct[15];
                    deriv_col(dp1[k], dp2[k], cp);
                    deriv_col(dt1[k], dt2[k], ct);
                    double gp = 0, gt = 0;
                    for (int i = 0; i < 15; ++i) { gp += c[i]*cp[i]; gt += c[i]*ct[i]; }
                    gv[k] = gp;
                    gT += gt / M;
                }
                gv[M] = gT;
                return val;
            };
            lbfgs(x, fg, 120, 15, 1e-10);
            double T = std::clamp(x[M], 1.5, 34.0); x[M] = T;
            std::vector<double> pv(x.begin(), x.begin() + M);
            Vec4 v1, v2; std::vector<Vec4> a, b;
            eval_sys(pv, T/M, 1.0, false, v1, a, b);
            eval_sys(pv, T/M, SQRT2, false, v2, a, b);
            cd cz = v2.p0 + v1.p0*v1.p0;
            double r[15] = {
                v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
                v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
                v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag(),
                cz_phase_deriv_only ? (std::conj(v2.p0)*v2.d0 - 2.0*std::conj(v1.p0)*v1.d0).imag() : 0.0
            };
            for (int i = 0; i < 14; ++i) lam[i] = std::clamp(lam[i] + rho*wmask[i]*r[i], -1e5, 1e5);
            if (cz_phase_deriv_only) lam[14] = std::clamp(lam[14] + rho*r[14], -1e5, 1e5);
        }
        double T = x[M];
        std::vector<double> pv(x.begin(), x.begin() + M);
        Vec4 v1, v2; std::vector<Vec4> a, b;
        eval_sys(pv, T/M, 1.0, false, v1, a, b);
        eval_sys(pv, T/M, SQRT2, false, v2, a, b);
        cd cz = v2.p0 + v1.p0*v1.p0;
        double r[15] = {
            v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
            v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
            v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag(),
            cz_phase_deriv_only ? (std::conj(v2.p0)*v2.d0 - 2.0*std::conj(v1.p0)*v1.d0).imag() : 0.0
        };
        double err2 = 0;
        for (int i = 0; i < 14; ++i) if (wmask[i] > 0) err2 += r[i]*r[i];
        if (cz_phase_deriv_only) err2 += r[14]*r[14];
        if (err2 < 1e-6) {
            std::lock_guard<std::mutex> lk(mtx);
            solved++;
            if (T < best_T) best_T = T;
        }
    }
    std::printf("%-42s | solved=%3d/%d | min T = %.6f\n", label.c_str(), solved, n_starts, best_T);
    std::fflush(stdout);
    return best_T;
}

int main() {
    int M = 64, N = 160;
    solve_subset("0. Non-robust CZ (gate only)",        {2,2,2,2,2,2, 0,0,0,0, 0,0,0,0}, false, M, N);
    solve_subset("1. CZ + pop-robust only (d11,d21=0)", {2,2,2,2,2,2, 0,0,1,1, 0,0,1,1}, false, M, N);
    solve_subset("2. CZ + pop + rel-CZ-phase robust",   {2,2,2,2,2,2, 0,0,1,1, 0,0,1,1}, true,  M, N);
    solve_subset("3. CZ + D1=0 only (|10> robust)",     {2,2,2,2,2,2, 1,1,1,1, 0,0,0,0}, false, M, N);
    solve_subset("4. CZ + D2=0 only (|11> robust)",     {2,2,2,2,2,2, 0,0,0,0, 1,1,1,1}, false, M, N);
    solve_subset("5. FULL robust CZ (all 11 eqs)",      {2,2,2,2,2,2, 1,1,1,1, 1,1,1,1}, false, M, N);
    return 0;
}
