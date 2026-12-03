#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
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
    std::vector<cd> epa(M);
    for (int k = 0; k < M; ++k) {
        cd ep(std::cos(phi[k]), std::sin(phi[k])), epc = std::conj(ep);
        epa[k] = ep;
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
        cd ep = epa[k], epc = std::conj(ep);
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

template <int N>
bool solveN(double A[N][N], const double b[N], double x[N]) {
    double M[N][N+1];
    for (int i = 0; i < N; ++i) { for (int j = 0; j < N; ++j) M[i][j]=A[i][j]; M[i][N]=b[i]; }
    for (int col = 0; col < N; ++col) {
        int piv = col; double best = std::abs(M[col][col]);
        for (int row = col+1; row < N; ++row) if (std::abs(M[row][col]) > best) { best = std::abs(M[row][col]); piv = row; }
        if (best < 1e-30) return false;
        if (piv != col) for (int j = col; j <= N; ++j) std::swap(M[col][j], M[piv][j]);
        double inv = 1.0 / M[col][col];
        for (int row = col+1; row < N; ++row) {
            double f = M[row][col] * inv;
            for (int j = col+1; j <= N; ++j) M[row][j] -= f * M[col][j];
        }
    }
    for (int i = N-1; i >= 0; --i) {
        double s = M[i][N];
        for (int j = i+1; j < N; ++j) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
    }
    return true;
}

struct EvalA { std::array<double, 14> r; double norm2; };

EvalA eval_alpha(const std::vector<double>& phi, double T, double alpha2,
                 const std::array<double, 14>& wmask, bool need_jac,
                 std::vector<double>* Jp = nullptr, std::array<double, 14>* JT = nullptr) {
    const int M = (int)phi.size();
    Vec4 v1, v2; std::vector<Vec4> dp1, dt1, dp2, dt2;
    eval_sys(phi, T/M, 1.0, need_jac, v1, dp1, dt1);
    eval_sys(phi, T/M, alpha2, need_jac, v2, dp2, dt2);
    cd cz = v2.p0 + v1.p0*v1.p0;
    double raw[14] = {
        v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
        v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
        v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag()
    };
    EvalA res; res.norm2 = 0;
    for (int i = 0; i < 14; ++i) { res.r[i] = wmask[i]*raw[i]; res.norm2 += res.r[i]*res.r[i]; }
    if (need_jac) {
        if (Jp) Jp->assign(14*M, 0.0);
        if (JT) JT->fill(0.0);
        for (int k = 0; k < M; ++k) {
            auto pack = [&](const Vec4& g1, const Vec4& g2, double out[14]) {
                cd dcz = g2.p0 + 2.0*v1.p0*g1.p0;
                out[0]=g1.p1.real(); out[1]=g1.p1.imag(); out[2]=g2.p1.real(); out[3]=g2.p1.imag();
                out[4]=dcz.real(); out[5]=dcz.imag();
                out[6]=g1.d0.real(); out[7]=g1.d0.imag(); out[8]=g1.d1.real(); out[9]=g1.d1.imag();
                out[10]=g2.d0.real(); out[11]=g2.d0.imag(); out[12]=g2.d1.real(); out[13]=g2.d1.imag();
            };
            double cp[14], ct[14];
            pack(dp1[k], dp2[k], cp); pack(dt1[k], dt2[k], ct);
            if (Jp) for (int i = 0; i < 14; ++i) (*Jp)[i*M + k] = wmask[i]*cp[i];
            if (JT) for (int i = 0; i < 14; ++i) (*JT)[i] += wmask[i]*ct[i]/M;
        }
    }
    return res;
}

double lm_alpha(std::vector<double>& phi, double T, double alpha2,
                const std::array<double, 14>& wmask, int max_iter, double tol = 1e-26) {
    const int M = (int)phi.size();
    std::vector<double> J;
    EvalA cur = eval_alpha(phi, T, alpha2, wmask, true, &J);
    double lam = 1e-3;
    for (int it = 0; it < max_iter; ++it) {
        if (cur.norm2 < tol) break;
        double G[14][14];
        for (int i = 0; i < 14; ++i) for (int j = i; j < 14; ++j) {
            double s = 0; for (int k = 0; k < M; ++k) s += J[i*M+k]*J[j*M+k];
            G[i][j] = G[j][i] = s;
        }
        bool acc = false;
        for (int tr = 0; tr < 12; ++tr) {
            double A[14][14], y[14];
            for (int i = 0; i < 14; ++i) { for (int j = 0; j < 14; ++j) A[i][j]=G[i][j]; A[i][i]+=lam; }
            if (!solveN<14>(A, cur.r.data(), y)) { lam *= 10.0; continue; }
            std::vector<double> pn = phi;
            for (int k = 0; k < M; ++k) {
                double st = 0; for (int i = 0; i < 14; ++i) st += J[i*M+k]*y[i];
                pn[k] -= st;
            }
            EvalA nxt = eval_alpha(pn, T, alpha2, wmask, false);
            if (nxt.norm2 < cur.norm2) {
                phi.swap(pn); cur = eval_alpha(phi, T, alpha2, wmask, true, &J);
                lam = std::max(1e-14, lam * 0.3); acc = true; break;
            } else lam = std::min(1e9, lam * 5.0);
        }
        if (!acc) break;
    }
    return cur.norm2;
}

double cont_T(std::vector<double>& phi, double& T, double alpha2,
              const std::array<double, 14>& wmask, double min_T = 6.0) {
    const int M = (int)phi.size();
    double step = 0.1;
    double n2 = lm_alpha(phi, T, alpha2, wmask, 100);
    if (n2 > 1e-20) return n2;
    while (T > min_T && step >= 1e-5) {
        double Ttry = std::max(min_T, T - step);
        std::vector<double> J; std::array<double, 14> JT;
        eval_alpha(phi, T, alpha2, wmask, true, &J, &JT);
        double G[14][14], rhs[14], y[14];
        for (int i = 0; i < 14; ++i) {
            rhs[i] = JT[i]*(Ttry - T);
            for (int j = i; j < 14; ++j) {
                double s = 0; for (int k = 0; k < M; ++k) s += J[i*M+k]*J[j*M+k];
                G[i][j] = G[j][i] = s;
            }
            G[i][i] += 1e-8;
        }
        std::vector<double> pt = phi;
        if (solveN<14>(G, rhs, y)) {
            for (int k = 0; k < M; ++k) {
                double dp = 0; for (int i = 0; i < 14; ++i) dp += J[i*M+k]*y[i];
                pt[k] -= dp;
            }
        }
        double n2t = lm_alpha(pt, Ttry, alpha2, wmask, 70);
        if (n2t < 1e-20) { phi.swap(pt); T = Ttry; n2 = n2t; step = std::min(0.25, step*1.25); }
        else {
            pt = phi; n2t = lm_alpha(pt, Ttry, alpha2, wmask, 70);
            if (n2t < 1e-20) { phi.swap(pt); T = Ttry; n2 = n2t; step = std::min(0.25, step*1.15); }
            else step *= 0.5;
        }
    }
    return n2;
}

int main() {
    int M = 128;
    std::array<double, 14> ones; ones.fill(1.0);

    // 1. Alpha-ratio homotopy: solve at alpha0 in {1.15, 1.25, 1.333, 1.50, 1.667, 1.85, 2.00},
    // minimize T at alpha0, then adiabatically morph alpha0 -> sqrt(2) (allowing T to adjust only if needed!),
    // then minimize T at sqrt(2)!
    std::vector<double> alphas = {1.15, 1.25, 1.333333333, 1.50, 1.666666667, 1.85, 2.00, 2.50};
    std::printf("=== ALPHA-RATIO HOMOTOPY (M=%d) ===\n", M);
    double global_best = 1e9;
    for (double a0 : alphas) {
        double best_a0 = 1e9, best_s2 = 1e9;
        int ok_s2 = 0;
        std::mutex mtx;
        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < 120; ++s) {
            std::mt19937_64 rng(50000 + (int)(a0*1000) + s*7919ULL);
            std::uniform_real_distribution<double> ua(-M_PI, M_PI);
            std::vector<double> phi(M);
            if (s % 2 == 0) {
                for (int k = 0; k < M; ++k) phi[k] = ua(rng);
            } else {
                int B = 6 + (s % 16);
                std::vector<double> v(B); for (auto& z : v) z = ua(rng);
                for (int k = 0; k < M; ++k) phi[k] = v[(k*B)/M];
            }
            double T = 18.0;
            if (lm_alpha(phi, T, a0, ones, 150) > 1e-20) continue;
            cont_T(phi, T, a0, ones, 5.0);
            double Ta0 = T;
            // Morph a0 -> SQRT2 in 20 steps; if infeasible at current T, bump T slightly (+0.15) to stay feasible
            bool alive = true;
            for (int st = 1; st <= 20; ++st) {
                double a = a0 + (SQRT2 - a0) * st / 20.0;
                int bumps = 0;
                while (lm_alpha(phi, T, a, ones, 80) > 1e-20) {
                    T += 0.25; bumps++;
                    if (bumps > 25 || T > 25.0) { alive = false; break; }
                }
                if (!alive) break;
                cont_T(phi, T, a, ones, 5.0);
            }
            if (alive) {
                cont_T(phi, T, SQRT2, ones, 5.0);
                std::lock_guard<std::mutex> lk(mtx);
                ok_s2++;
                if (Ta0 < best_a0) best_a0 = Ta0;
                if (T < best_s2) best_s2 = T;
                if (T < global_best) {
                    global_best = T;
                    if (T < 14.32) {
                        std::printf("  !!! ALPHA HOMOTOPY HIT (a0=%.3f seed=%d): T=%.8f !!!\n", a0, s, T);
                        std::ofstream f("homotopy_hit.txt");
                        f << std::setprecision(17) << T << " " << M << "\n";
                        for (double p : phi) f << p << "\n";
                    }
                }
            }
        }
        std::printf("  a0=%6.3f: min T(a0)=%9.5f  -->  min T(sqrt2)=%9.5f  (ok=%d/120)\n",
                    a0, best_a0, best_s2, ok_s2);
        std::fflush(stdout);
    }

    // 2. High-M (M=256) direct continuation from T=17.0 with extreme diversity (500 starts)
    // including high-frequency, composite pi-jumps, multi-winding W=1..20!
    std::printf("\n=== HIGH-M (M=256) EXTREME DIVERSITY SEARCH (500 starts) ===\n");
    int M2 = 256;
    double best256 = 1e9;
    std::vector<double> Ts256;
    std::mutex mtx2;
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < 500; ++s) {
        std::mt19937_64 rng(88888 + s*100003ULL);
        std::uniform_real_distribution<double> ua(-M_PI, M_PI), u01(0, 1);
        std::normal_distribution<double> nd(0, 1);
        std::vector<double> phi(M2, 0.0);
        int fam = s % 5;
        if (fam == 0) {
            // High winding W in [-15, 15]
            int W = 1 + (s/5)%15; if (s & 1) W = -W;
            for (int k = 0; k < M2; ++k) phi[k] = 2*M_PI*W*(k+0.5)/M2 + nd(rng)*0.5;
        } else if (fam == 1) {
            // Sharp pi-jumps (3..30 jumps)
            int B = 3 + (s/5)%28;
            for (int k = 0; k < M2; ++k) phi[k] = (((k*B)/M2) % 2) * M_PI + nd(rng)*0.1;
        } else if (fam == 2) {
            // Random iid
            for (int k = 0; k < M2; ++k) phi[k] = ua(rng);
        } else if (fam == 3) {
            // High-frequency sine
            double A = 1.0 + 8.0*u01(rng), w = 2.0 + 20.0*u01(rng);
            for (int k = 0; k < M2; ++k) phi[k] = A * std::sin(w * (k+0.5)/M2 * 17.0);
        } else {
            // Random piecewise constant blocks (8..40 blocks)
            int B = 8 + (s/5)%33;
            std::vector<double> v(B); for (auto& z : v) z = ua(rng);
            for (int k = 0; k < M2; ++k) phi[k] = v[(k*B)/M2];
        }
        double T = 17.5;
        if (lm_alpha(phi, T, SQRT2, ones, 150) < 1e-20) {
            cont_T(phi, T, SQRT2, ones, 7.5);
            std::lock_guard<std::mutex> lk(mtx2);
            Ts256.push_back(T);
            if (T < best256) {
                best256 = T;
                std::printf("  [M=256 seed=%d fam=%d] NEW BEST T=%.8f\n", s, fam, best256);
                std::fflush(stdout);
                if (T < 14.318) {
                    std::ofstream f("hit_M256.txt");
                    f << std::setprecision(17) << T << " " << M2 << "\n";
                    for (double p : phi) f << p << "\n";
                }
            }
        }
    }
    std::sort(Ts256.begin(), Ts256.end());
    std::printf("M=256 done: solved=%zu/500. Top clusters:\n", Ts256.size());
    int sh = 0;
    for (size_t i = 0; i < Ts256.size(); ) {
        size_t j = i;
        while (j < Ts256.size() && Ts256[j] - Ts256[i] < 0.01) ++j;
        if (sh < 15) { std::printf("  T=%.6f .. %.6f (n=%zu)\n", Ts256[i], Ts256[j-1], j-i); sh++; }
        i = j;
    }
    return 0;
}
