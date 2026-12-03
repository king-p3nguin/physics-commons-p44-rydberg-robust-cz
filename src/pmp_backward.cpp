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

// Forward RHS: dv/dt = M(om) v, dl/dt = -M(om)^dagger l
// Note: om = sgn * S / |S|. For backward integration from T to 0, we just integrate with step -h!
inline void pmp_rhs(const PMPState& s, PMPState& ds, double sgn = 1.0) {
    cd S = pmp_switching(s);
    double nS = std::abs(S);
    cd om = (nS > 1e-15) ? (sgn * S / nS) : cd(1.0, 0.0);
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

// Evaluate backward PMP from t=T to t=0 for parameter x = [nu[0..10], T] (12 params, or fix nu[1]=0 -> 11 params!)
// Wait: let's keep all 11 nu's (unit-normalized inside) + T = 12 params so there is zero coordinate singularity!
// Sign of nu determines om = +S/|S| vs -S/|S| (flipping nu -> -nu flips S -> -S, so sgn=+1 covers BOTH signs!).
struct BackEval {
    std::array<double, 14> r;
    double norm2, gate2, deriv2;
    double min_S, max_S;
};

BackEval eval_backward(const double x[12], int Nsteps, std::vector<double>* out_phi = nullptr) {
    double nu[11];
    double nrm = 0;
    for (int i = 0; i < 11; ++i) { nu[i] = x[i]; nrm += nu[i]*nu[i]; }
    nrm = std::sqrt(std::max(nrm, 1e-30));
    for (int i = 0; i < 11; ++i) nu[i] /= nrm;
    double T = x[11];

    PMPState s{};
    // Terminal state with z1 = 1, z2 = -1:
    s.v1[0] = cd(1, 0);
    s.v2[0] = cd(-1, 0);
    // Terminal costate from nu (exact mapping verified to 6.5e-18!):
    // l1T = [nu4*(-2i*z1), nu0 + i*nu1, nu5*(i*z1), nu6 + i*nu7]
    // l2T = [nu4*(i*z2),   nu2 + i*nu3, nu8*(i*z2), nu9 + i*nu10]
    s.l1[0] = cd(0, -2.0 * nu[4]);
    s.l1[1] = cd(nu[0], nu[1]);
    s.l1[2] = cd(0, nu[5]);
    s.l1[3] = cd(nu[6], nu[7]);
    s.l2[0] = cd(0, -nu[4]);
    s.l2[1] = cd(nu[2], nu[3]);
    s.l2[2] = cd(0, -nu[8]);
    s.l2[3] = cd(nu[9], nu[10]);

    double h = -T / Nsteps; // backward!
    double minS = 1e9, maxS = 0.0;
    if (out_phi) out_phi->resize(Nsteps);

    for (int step = 0; step < Nsteps; ++step) {
        cd S0 = pmp_switching(s);
        double aS = std::abs(S0);
        if (aS < minS) minS = aS;
        if (aS > maxS) maxS = aS;

        PMPState k1, k2, k3, k4;
        pmp_rhs(s, k1, 1.0);
        PMPState smid = pmp_add(s, k1, 0.5*h);
        if (out_phi) {
            cd Sm = pmp_switching(smid);
            (*out_phi)[Nsteps - 1 - step] = std::arg(Sm);
        }
        pmp_rhs(smid, k2, 1.0);
        pmp_rhs(pmp_add(s, k2, 0.5*h), k3, 1.0);
        pmp_rhs(pmp_add(s, k3, h), k4, 1.0);
        for (int i = 0; i < 4; ++i) {
            s.v1[i] += (h/6.0)*(k1.v1[i] + 2.0*k2.v1[i] + 2.0*k3.v1[i] + k4.v1[i]);
            s.v2[i] += (h/6.0)*(k1.v2[i] + 2.0*k2.v2[i] + 2.0*k3.v2[i] + k4.v2[i]);
            s.l1[i] += (h/6.0)*(k1.l1[i] + 2.0*k2.l1[i] + 2.0*k3.l1[i] + k4.l1[i]);
            s.l2[i] += (h/6.0)*(k1.l2[i] + 2.0*k2.l2[i] + 2.0*k3.l2[i] + k4.l2[i]);
        }
    }

    // At t=0: v1(0) = (e^{-i th1}, 0, 0, 0), v2(0) = (e^{-2i th1}, 0, 0, 0)
    // Wait: check v2[0] - v1[0]^2 = 0!
    // Check: forward U1(T)(1,0)=(e^{i th1},0), U2(T)(1,0)=(-e^{2i th1},0).
    // Backward U1(T)^dag (1,0) = (e^{-i th1},0), U2(T)^dag (-1,0) = (e^{-2i th1}, 0).
    // YES! So v2[0] - v1[0]*v1[0] == 0!!
    // Also check d1(0), d2(0) == 0!
    // Wait: backward of d(T)=0 with M_k = [[G,0],[Gp,G]]: M_k^{-1} = [[G^dag, 0], [-G^dag Gp G^dag, G^dag]],
    // so backward ODE integrates d(t) from d(T)=0 to d(0) = -U(T)^dag V(T) v(0) = 0 iff V(T) v(0) = 0!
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
    res.min_S = minS; res.max_S = maxS;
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

// 12D Levenberg-Marquardt on x = [nu[0..10], T] (with T clamped to [T_lo, T_hi])
double pmp_lm(double x[12], int Nsteps, double T_lo, double T_hi, int max_iter,
              double w_gate = 2.0, double tol = 1e-22) {
    auto obj = [&](const BackEval& e) { return w_gate * e.gate2 + e.deriv2; };
    auto normalize_nu = [](double v[12]) {
        double n = 0; for (int i = 0; i < 11; ++i) n += v[i]*v[i];
        n = std::sqrt(std::max(n, 1e-30));
        for (int i = 0; i < 11; ++i) v[i] /= n;
    };
    normalize_nu(x);
    BackEval cur = eval_backward(x, Nsteps);
    double cur_obj = obj(cur);
    double lam = 1e-2;
    double sg = std::sqrt(w_gate);

    for (int it = 0; it < max_iter; ++it) {
        if (cur_obj < tol) break;
        // Central or forward finite difference 14 x 12 Jacobian
        double J[14][12];
        double eps = 1e-7;
        for (int col = 0; col < 12; ++col) {
            double xp[12];
            std::memcpy(xp, x, sizeof(xp));
            xp[col] += eps;
            BackEval ep = eval_backward(xp, Nsteps);
            for (int row = 0; row < 14; ++row) {
                double w = (row < 6) ? sg : 1.0;
                J[row][col] = w * (ep.r[row] - cur.r[row]) / eps;
            }
        }
        // Normal equations (12 x 12): (J^T J + lam I) dx = -J^T r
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
            if (xn[11] < T_lo || xn[11] > T_hi) { lam *= 5.0; continue; }
            normalize_nu(xn);
            BackEval nxt = eval_backward(xn, Nsteps);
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

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--test") {
        // Test with nu from ref_1024.txt (with flipped sign since S = -exp(i*phi) earlier!)
        double x[12] = {
            +0.34486582, -0.50233829, -0.30756319, +0.21740382, -0.05750000,
            -0.50798900, +0.09433025, +0.33947305, +0.25669700, -0.12118265, -0.14417419,
            14.318853
        };
        BackEval e0 = eval_backward(x, 1024);
        std::printf("Init from ref_1024 nu: norm2=%.3e (g2=%.3e d2=%.3e) |S|=[%.6f, %.6f]\n",
                    e0.norm2, e0.gate2, e0.deriv2, e0.min_S, e0.max_S);
        pmp_lm(x, 1024, 14.0, 14.5, 50, 1.0, 1e-26);
        BackEval e1 = eval_backward(x, 2048);
        std::printf("After 12D PMP-LM (N=1024->2048): T=%.12f norm2=%.3e |S|=[%.8f, %.8f]\n",
                    x[11], e1.norm2, e1.min_S, e1.max_S);
        pmp_lm(x, 2048, 14.0, 14.5, 40, 1.0, 1e-28);
        BackEval e2 = eval_backward(x, 4096);
        std::printf("After 12D PMP-LM (N=2048->4096): T=%.12f norm2=%.3e |S|=[%.8f, %.8f]\n",
                    x[11], e2.norm2, e2.min_S, e2.max_S);
        return 0;
    }

    int n_starts = (argc > 1) ? std::atoi(argv[1]) : 5000;
    double T_lo = (argc > 2) ? std::atof(argv[2]) : 7.6;
    double T_hi = (argc > 3) ? std::atof(argv[3]) : 14.4;
    int seed_base = (argc > 4) ? std::atoi(argv[4]) : 5000;

    std::printf("Running 12D Backward PMP-LM: starts=%d, T in [%.2f, %.2f], threads=%d\n",
                n_starts, T_lo, T_hi, omp_get_max_threads());
    std::fflush(stdout);

    std::vector<double> hit_Ts;
    double best_T = 1e9;
    std::mutex mtx;
    std::atomic<int> hits{0};

    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < n_starts; ++s) {
        std::mt19937_64 rng(seed_base + s * 1000033ULL);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::uniform_real_distribution<double> uT(T_lo, T_hi);

        double x[12];
        double nrm = 0;
        for (int i = 0; i < 11; ++i) { x[i] = nd(rng); nrm += x[i]*x[i]; }
        nrm = std::sqrt(nrm);
        for (int i = 0; i < 11; ++i) x[i] /= nrm;
        x[11] = uT(rng);

        // Coarse N=256 first
        double obj = pmp_lm(x, 256, T_lo, T_hi, 70, 2.0, 1e-18);
        if (obj < 1e-6) {
            obj = pmp_lm(x, 512, T_lo, T_hi, 60, 1.0, 1e-24);
        }
        if (obj < 1e-16) {
            BackEval ev = eval_backward(x, 1024);
            if (ev.norm2 < 1e-12) {
                pmp_lm(x, 1024, T_lo, T_hi, 40, 1.0, 1e-26);
                ev = eval_backward(x, 2048);
                if (ev.norm2 < 1e-14) {
                    hits++;
                    std::lock_guard<std::mutex> lk(mtx);
                    hit_Ts.push_back(x[11]);
                    if (x[11] < best_T) {
                        best_T = x[11];
                        std::printf("  [PMP-LM HIT seed=%d] NEW BEST T=%.10f | n2=%.2e |S|=[%.5f,%.5f]\n",
                                    s, best_T, ev.norm2, ev.min_S, ev.max_S);
                        std::fflush(stdout);
                        std::vector<double> phi;
                        eval_backward(x, 1024, &phi);
                        std::ofstream f("pmp_best.txt");
                        f << std::setprecision(17) << best_T << " " << phi.size() << "\n";
                        for (double p : phi) f << p << "\n";
                    }
                }
            }
        }
    }

    std::sort(hit_Ts.begin(), hit_Ts.end());
    std::printf("PMP-LM done: hits=%d/%d. Distinct extremal T values:\n", hits.load(), n_starts);
    for (size_t i = 0; i < hit_Ts.size(); ) {
        size_t j = i;
        while (j < hit_Ts.size() && hit_Ts[j] - hit_Ts[i] < 1e-3) ++j;
        std::printf("  T=%.10f (count=%zu)\n", hit_Ts[i], j - i);
        i = j;
    }
    return 0;
}
