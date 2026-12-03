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

void eval_sys(const std::vector<double>& phi, const std::vector<double>& dt, double alpha,
              bool need_jac, Vec4& fv, std::vector<Vec4>& dv_p, std::vector<Vec4>& dv_t) {
    const int M = (int)phi.size();
    std::vector<Vec4> st(M + 1);
    st[0] = {cd(1,0), cd(0,0), cd(0,0), cd(0,0)};
    std::vector<double> ca(M), sa(M), tha(M); std::vector<cd> epa(M);
    for (int k = 0; k < M; ++k) {
        double th = 0.5*alpha*dt[k], c = std::cos(th), s = std::sin(th);
        cd ep(std::cos(phi[k]), std::sin(phi[k])), epc = std::conj(ep);
        ca[k]=c; sa[k]=s; tha[k]=th; epa[k]=ep;
        cd g01 = cd(0,-1)*ep*s, g10 = cd(0,-1)*epc*s;
        double gp00 = -th*s;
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
    double fac = 0.5*alpha;
    for (int k = M-1; k >= 0; --k) {
        double c=ca[k], s=sa[k], th=tha[k]; cd ep=epa[k], epc=std::conj(ep);
        const Vec4& v = st[k];
        {
            cd dp0 = ep*s*v.p1, dp1 = -epc*s*v.p0;
            cd dd0 = ep*s*v.d1 + ep*(th*c)*v.p1, dd1 = -epc*s*v.d0 - epc*(th*c)*v.p0;
            dv_p[k] = { P.a00*dp0+P.a01*dp1, P.a10*dp0+P.a11*dp1,
                        Q.a00*dp0+Q.a01*dp1+P.a00*dd0+P.a01*dd1,
                        Q.a10*dp0+Q.a11*dp1+P.a10*dd0+P.a11*dd1 };
        }
        {
            double dg00 = -s, dgp00 = -s - th*c, a_off = c - th*s;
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
        Mat2 Gp = {cd(-th*s,0), cd(0,-1)*ep*(th*c), cd(0,-1)*epc*(th*c), cd(-th*s,0)};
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

// Symmetry parameterization mapping z -> phi[M]
// sym_type: 0=none, 1=odd (phi[M-1-k]=-phi[k]), 2=even (phi[M-1-k]=phi[k]),
//           3=2-lobe (phi[k+M/2]=phi[k]+chi), 4=3-lobe (phi[k+j*M/3]=phi[k]+chi_j)
void expand_sym(const std::vector<double>& z, int M, int sym_type, std::vector<double>& phi) {
    phi.resize(M);
    if (sym_type == 0) { phi = z; return; }
    if (sym_type == 1) {
        int H = M / 2;
        for (int k = 0; k < H; ++k) { phi[k] = z[k]; phi[M-1-k] = -z[k]; }
    } else if (sym_type == 2) {
        int H = M / 2;
        for (int k = 0; k < H; ++k) { phi[k] = z[k]; phi[M-1-k] = z[k]; }
    } else if (sym_type == 3) {
        int H = M / 2; double chi = z[H];
        for (int k = 0; k < H; ++k) { phi[k] = z[k]; phi[k+H] = z[k] + chi; }
    } else if (sym_type == 4) {
        int L = M / 3; double c1 = z[L], c2 = z[L+1];
        for (int k = 0; k < L; ++k) { phi[k]=z[k]; phi[k+L]=z[k]+c1; phi[k+2*L]=z[k]+c2; }
    }
}

int sym_dim(int M, int sym_type) {
    if (sym_type == 0) return M;
    if (sym_type == 1 || sym_type == 2) return M / 2;
    if (sym_type == 3) return M / 2 + 1;
    return M / 3 + 2;
}

struct Res14 { std::array<double, 14> r; double norm2; };

Res14 eval_sym(const std::vector<double>& z, double T, int M, int sym_type,
               const std::array<double, 14>& wmask, bool need_jac,
               std::vector<double>* Jz = nullptr, std::array<double, 14>* JT = nullptr) {
    std::vector<double> phi, dt(M, T / M);
    expand_sym(z, M, sym_type, phi);
    Vec4 v1, v2; std::vector<Vec4> dp1, dt1, dp2, dt2;
    eval_sys(phi, dt, 1.0, need_jac, v1, dp1, dt1);
    eval_sys(phi, dt, SQRT2, need_jac, v2, dp2, dt2);
    cd cz = v2.p0 + v1.p0*v1.p0;
    double raw[14] = {
        v1.p1.real(), v1.p1.imag(), v2.p1.real(), v2.p1.imag(), cz.real(), cz.imag(),
        v1.d0.real(), v1.d0.imag(), v1.d1.real(), v1.d1.imag(),
        v2.d0.real(), v2.d0.imag(), v2.d1.real(), v2.d1.imag()
    };
    Res14 res; res.norm2 = 0;
    for (int i = 0; i < 14; ++i) { res.r[i] = wmask[i] * raw[i]; res.norm2 += res.r[i]*res.r[i]; }
    if (need_jac) {
        int D = sym_dim(M, sym_type);
        if (Jz) Jz->assign(14 * D, 0.0);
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
            pack(dp1[k], dp2[k], cp);
            pack(dt1[k], dt2[k], ct);
            if (JT) for (int i = 0; i < 14; ++i) (*JT)[i] += wmask[i] * ct[i] / M;
            if (Jz) {
                for (int i = 0; i < 14; ++i) {
                    double v = wmask[i] * cp[i];
                    if (sym_type == 0) (*Jz)[i*D + k] += v;
                    else if (sym_type == 1) {
                        int H = M/2;
                        if (k < H) (*Jz)[i*D + k] += v; else (*Jz)[i*D + (M-1-k)] -= v;
                    } else if (sym_type == 2) {
                        int H = M/2;
                        if (k < H) (*Jz)[i*D + k] += v; else (*Jz)[i*D + (M-1-k)] += v;
                    } else if (sym_type == 3) {
                        int H = M/2;
                        if (k < H) (*Jz)[i*D + k] += v; else { (*Jz)[i*D + (k-H)] += v; (*Jz)[i*D + H] += v; }
                    } else {
                        int L = M/3;
                        if (k < L) (*Jz)[i*D + k] += v;
                        else if (k < 2*L) { (*Jz)[i*D + (k-L)] += v; (*Jz)[i*D + L] += v; }
                        else { (*Jz)[i*D + (k-2*L)] += v; (*Jz)[i*D + L + 1] += v; }
                    }
                }
            }
        }
    }
    return res;
}

double lm_sym(std::vector<double>& z, double T, int M, int sym_type,
              const std::array<double, 14>& wmask, int max_iter, double tol = 1e-26) {
    int D = sym_dim(M, sym_type);
    std::vector<double> J;
    Res14 cur = eval_sym(z, T, M, sym_type, wmask, true, &J);
    double lam = 1e-3;
    for (int it = 0; it < max_iter; ++it) {
        if (cur.norm2 < tol) break;
        double G[14][14];
        for (int i = 0; i < 14; ++i) {
            for (int j = i; j < 14; ++j) {
                double s = 0; for (int k = 0; k < D; ++k) s += J[i*D+k]*J[j*D+k];
                G[i][j] = G[j][i] = s;
            }
        }
        bool acc = false;
        for (int tr = 0; tr < 12; ++tr) {
            double A[14][14], y[14];
            for (int i = 0; i < 14; ++i) { for (int j = 0; j < 14; ++j) A[i][j]=G[i][j]; A[i][i]+=lam; }
            if (!solveN<14>(A, cur.r.data(), y)) { lam *= 10.0; continue; }
            std::vector<double> zn = z;
            for (int k = 0; k < D; ++k) {
                double st = 0; for (int i = 0; i < 14; ++i) st += J[i*D+k]*y[i];
                zn[k] -= st;
            }
            Res14 nxt = eval_sym(zn, T, M, sym_type, wmask, false);
            if (nxt.norm2 < cur.norm2) {
                z.swap(zn); cur = eval_sym(z, T, M, sym_type, wmask, true, &J);
                lam = std::max(1e-14, lam * 0.3); acc = true; break;
            } else lam = std::min(1e9, lam * 5.0);
        }
        if (!acc) break;
    }
    return cur.norm2;
}

double cont_sym(std::vector<double>& z, double& T, int M, int sym_type,
                const std::array<double, 14>& wmask, double min_T = 7.5) {
    int D = sym_dim(M, sym_type);
    double step = 0.1;
    double n2 = lm_sym(z, T, M, sym_type, wmask, 120);
    if (n2 > 1e-20) return n2;
    while (T > min_T && step >= 1e-5) {
        double Ttry = std::max(min_T, T - step);
        std::vector<double> J; std::array<double, 14> JT;
        eval_sym(z, T, M, sym_type, wmask, true, &J, &JT);
        double G[14][14], rhs[14], y[14];
        for (int i = 0; i < 14; ++i) {
            rhs[i] = JT[i] * (Ttry - T);
            for (int j = i; j < 14; ++j) {
                double s = 0; for (int k = 0; k < D; ++k) s += J[i*D+k]*J[j*D+k];
                G[i][j] = G[j][i] = s;
            }
            G[i][i] += 1e-8;
        }
        std::vector<double> zt = z;
        if (solveN<14>(G, rhs, y)) {
            for (int k = 0; k < D; ++k) {
                double dp = 0; for (int i = 0; i < 14; ++i) dp += J[i*D+k]*y[i];
                zt[k] -= dp;
            }
        }
        double n2t = lm_sym(zt, Ttry, M, sym_type, wmask, 80);
        if (n2t < 1e-20) { z.swap(zt); T = Ttry; n2 = n2t; step = std::min(0.25, step * 1.25); }
        else {
            zt = z; n2t = lm_sym(zt, Ttry, M, sym_type, wmask, 80);
            if (n2t < 1e-20) { z.swap(zt); T = Ttry; n2 = n2t; step = std::min(0.25, step * 1.15); }
            else step *= 0.5;
        }
    }
    return n2;
}

int main() {
    int M = 96; // divisible by 2 and 3!
    std::array<double, 14> ones; ones.fill(1.0);
    const char* snames[5] = {"0: Unconstrained", "1: Odd phi(T-t)=-phi(t)", "2: Even phi(T-t)=phi(t)",
                             "3: 2-lobe periodic+shift", "4: 3-lobe periodic+shift"};
    for (int sym = 1; sym <= 4; ++sym) {
        double best_T = 1e9; int solved = 0;
        std::mutex mtx;
        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < 300; ++s) {
            std::mt19937_64 rng(7000 + sym*100000 + s*7919ULL);
            std::uniform_real_distribution<double> ua(-M_PI, M_PI);
            int D = sym_dim(M, sym);
            std::vector<double> z(D);
            for (int k = 0; k < D; ++k) z[k] = ua(rng);
            double T = 18.0;
            if (lm_sym(z, T, M, sym, ones, 150) < 1e-20) {
                cont_sym(z, T, M, sym, ones, 7.5);
                std::lock_guard<std::mutex> lk(mtx);
                solved++;
                if (T < best_T) best_T = T;
            }
        }
        std::printf("%-28s | solved=%3d/300 | min T (M=%d) = %.8f\n", snames[sym], solved, M, best_T);
        std::fflush(stdout);
    }

    // Also exact constraint ablation with LM + continuation!
    struct Abl { const char* name; std::array<double, 14> mask; };
    std::vector<Abl> abls = {
        {"A: Non-robust CZ only",            {1,1,1,1,1,1, 0,0,0,0, 0,0,0,0}},
        {"B: CZ + pop-robust (d11,d21=0)",   {1,1,1,1,1,1, 0,0,1,1, 0,0,1,1}},
        {"C: CZ + D1=0 only (|10> robust)",  {1,1,1,1,1,1, 1,1,1,1, 0,0,0,0}},
        {"D: CZ + D2=0 only (|11> robust)",  {1,1,1,1,1,1, 0,0,0,0, 1,1,1,1}},
        {"E: CZ + D1,D2 phase only (d10,d20)",{1,1,1,1,1,1, 1,1,0,0, 1,1,0,0}},
        {"F: FULL robust CZ",                {1,1,1,1,1,1, 1,1,1,1, 1,1,1,1}}
    };
    std::printf("\n--- Constraint Ablation (M=%d, LM + continuation) ---\n", M);
    for (auto& ab : abls) {
        double best_T = 1e9; int solved = 0;
        std::mutex mtx;
        #pragma omp parallel for schedule(dynamic)
        for (int s = 0; s < 200; ++s) {
            std::mt19937_64 rng(9000 + s*7919ULL);
            std::uniform_real_distribution<double> ua(-M_PI, M_PI);
            std::vector<double> z(M);
            for (int k = 0; k < M; ++k) z[k] = ua(rng);
            double T = 16.5;
            if (lm_sym(z, T, M, 0, ab.mask, 150) < 1e-20) {
                cont_sym(z, T, M, 0, ab.mask, 6.0);
                std::lock_guard<std::mutex> lk(mtx);
                solved++;
                if (T < best_T) best_T = T;
            }
        }
        std::printf("%-36s | solved=%3d/200 | min T = %.8f\n", ab.name, solved, best_T);
        std::fflush(stdout);
    }
    return 0;
}
