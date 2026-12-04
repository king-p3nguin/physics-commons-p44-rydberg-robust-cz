# Physics Commons Problem 44 (`rydberg-robust-cz`): Certified L2 Pulse & Interval-Verified Impossibility of L3 / L4

## Summary of Results

We address the target-attainability and quantum-speed-limit questions posed in Physics Commons Problem 44 ([`rydberg-robust-cz`](https://openrsi.foundation/openrsi-physics/#task-rydberg-robust-cz)):

1. **Interval-Certified L2 Pulse (`submission/pulse.json`, Level A, Milestone L2):**
   - Constructed from scratch (without using any published pulse arrays) via 12-dimensional continuous-time Pontryagin Maximum Principle numerical shooting (numerical shooting estimate $T^* \approx 14.318737248575$, not a validated existence proof) and $M = 2048$ piecewise-constant refinement.
   - Exact rational duration:
     $$T = \frac{6991585125379}{488281250000} = 14.318766336776192 \le 14.318767$$
     (within $2.9 \times 10^{-5}$ of the numerical continuum shooting estimate $14.318737248575$).
   - Official checker verdict (`check_output.txt`): `valid: true`, `level: "A"`, `milestone: "L2"`, `score: 30.0` (rescaled to `20.0` by `tests/judge.py`), `state_error2_upper = 7.99e-30` ($\le 10^{-10}$), `derivative_norm_upper = 2.15e-13` ($\le 10^{-8}$), `infidelity_upper = 4.95e-30` ($\le 10^{-10}$), `enclosure_width = 6.11e-56` ($\le 10^{-12}$), verified in `12.52 s`.

2. **First Rigorous Quantum Speed Limit & Impossibility Proof for L3 ($T < 14.315$), Waypoint ($14.28$), and L4 ($T \le 13.50$):**
   Using a **Paley–Wiener entire-function duality theorem** on the return amplitude $h(\alpha) = \langle 0 | U_\alpha(T) | 0 \rangle \in B_{T/2}^\infty$, paired with continuous-frequency WKB Dirac-atom + $L = T/2$ cosine-residual dual witnesses, analytic zero-quadrature tail bounds, exact radial/tangential checker-tolerance bounds, and 30-digit outward-rounded `mpmath.iv` interval verification across the entire single-qubit phase circle $\theta_1 \in (-\pi, \pi]$, we **rigorously prove** (for *all* measurable global controls $|\Omega(t)| \le 1$ and *all* segment counts $M \ge 1$):
   - **Theorem 1 (Exact L3 threshold, full checker tolerances):** No pulse passing Problem 44's checker exists for any $T \le 14.315000$. Consequently, **Milestone L3 ($T < 14.315$), the pre-registered waypoint ($T = 14.28$), and Milestone L4 ($T \le 13.50$, 100 pts) are mathematically unattainable.**
   - **Theorem 2 (Strictly inside L2, full checker tolerances):** No passing pulse exists for any $T \le 14.316000$, bracketing the minimum checker-passing duration strictly inside L2 to within **$0.020\%$**:
     $$14.316000 < T_{\min,\text{tol}} \le \frac{6991585125379}{488281250000} = 14.318766336776192 \le 14.318767.$$
   - **Theorem 3 (Exact zero-error amplitude-robust CZ lower bound):** No exact zero-error first-order amplitude-robust global Rydberg CZ pulse exists for any $T \le 14.317500$:
     $$T_{\min,\text{exact}} > 14.317500.$$
     *(Here $14.318737248575$ is a numerical shooting estimate only, not a validated existence proof for an exact zero-error pulse; both the optimal duration and uniqueness remain open.)*

*(Exact saved certificate statistics and verification outputs are logged in `proof/verification_output.txt`.)*

### Saved Interval-Verified Certificates (`proof/verification_output.txt`)

| Certificate | Duration $T$ | Mode | Witnesses | Covered Interval (in $\pi$) | Max Adjacent Gap | Min 30-digit IV LB | Pure 35-digit Zero-Float64 Worst Witness | Verify Time |
|---|---|---|---|---|---|---|---|---|
| `cert_T14.3150_tol.json` | `14.3150` (L3 threshold) | Full checker tol | 501 | `[-0.14580252, +1.00025576]` | `-2.088e-6 rad` | **`1.002169887 > 1`** | `1.002169887` (`w = 1.61e-24`) | `17.8 s` |
| `cert_T14.3160_tol.json` | `14.3160` (inside L2) | Full checker tol | 578 | `[-0.14578872, +1.00025564]` | `-9.958e-7 rad` | **`1.001050789 > 1`** | `1.001050789` (`w = 2.13e-24`) | `26.8 s` |
| `cert_T14.3175_exact.json` | `14.3175` (exact QSL) | Exact zero-error | 573 | `[-0.14576989, +1.00025788]` | `-9.556e-7 rad` | **`1.000969841 > 1`** | `1.000969841` (`w = 2.06e-24`) | `27.4 s` |

*Verification arithmetic note:* `proof/verify_certificate.py` evaluates all base tables, boundary derivatives, analytic tail bounds, tolerance drops, and phase-Lipschitz quadratic margins directly in 30-digit outward-rounded `mpmath.iv` interval arithmetic. For the non-uniform atom matrix-vector product $P_{\text{ev}} w$, it encloses outward-rounded 30-digit interval tables using Higham's rigorous IEEE-754 inner-product error bound $(R + 4) \cdot 2^{-52}$ (achieving total TV interval width $\le 3.80 \times 10^{-13}$); additionally, the worst-case witness of every certificate is independently re-verified with zero float64 operations at all in pure 35-digit `mpmath.iv` (`--pure-check-worst`, interval width $\le 2.13 \times 10^{-24}$), matching to all 9 printed digits.

---

## Mathematical Proof Overview

### 1. Exact Problem Reductions
- **Zero-drift unit-amplitude theorem:** For any measurable complex drive $\Omega(t)$ with $|\Omega(t)| \le 1$, the single-atom Hamiltonian $H_\alpha(t) = \frac{\alpha}{2}(\Omega_x(t)\sigma_x - \Omega_y(t)\sigma_y)$ ($\alpha \in \{1, \sqrt{2}\}$) is homogeneous of degree 1 in $\Omega(t)$ with zero drift. Arc-length reparameterization $ds = |\Omega(t)|\,dt$ produces identical final states and first-order amplitude derivatives in duration $T_{\text{eff}} = \int_0^T |\Omega(t)|\,dt \le T$.
- **Exact antisymmetric-error cancellation:** In the $\{|11\rangle, |W\rangle, |D\rangle\}$ basis ($|W\rangle = (|r1\rangle + |1r\rangle)/\sqrt{2}$, $|D\rangle = (|r1\rangle - |1r\rangle)/\sqrt{2}$), the antisymmetric perturbation $\partial H_{11}/\partial e_-$ couples $|11\rangle$ exclusively to the stationary state $|D\rangle$, yielding $D_{-,D}(T) = \sqrt{2}\,c_{r1}(T)$ identically. Thus the three-state block reduces exactly to the two-state $\alpha = \sqrt{2}$ system with squared derivative norm $\|y[7:10]\|^2 = \frac{1}{4}(2|h'(\sqrt{2})|^2 + 2|p_1'(\sqrt{2})|^2 + |p_1(\sqrt{2})|^2)$.
- **Conjugation symmetry ($\theta_1 \mapsto -\theta_1$):** Replacing $\Omega(t) \mapsto \Omega^*(t)$ maps $h(\alpha) \mapsto h(\alpha)^*$ with identical duration, amplitude cap, and checker errors. Excluding $\theta_1 \in [0, \pi]$ therefore excludes the entire circle $(-\pi, \pi]$.

### 2. Paley–Wiener Bernstein Space Relaxation
Let $U_\alpha(T) = \mathcal{T}\exp(-i\frac{\alpha}{2}\int_0^T (\Omega_x(t)\sigma_x - \Omega_y(t)\sigma_y)\,dt)$, $h(\alpha) = \langle 0 | U_\alpha(T) | 0 \rangle$, and $p_1(\alpha) = \langle 1 | U_\alpha(T) | 0 \rangle$.
- Because $\sigma_z H_\alpha(t) \sigma_z = -H_\alpha(t)$, $h(-\alpha) = h(\alpha)$ is **even** and $h(0) = 1$.
- For $\alpha \in \mathbb{R}$, $U_\alpha(T) \in SU(2) \implies |h(\alpha)|^2 + |p_1(\alpha)|^2 = 1 \implies \|h\|_{L^\infty(\mathbb{R})} \le 1$, $\|p_1\|_{L^\infty(\mathbb{R})} \le 1$.
- For $\alpha \in \mathbb{C}$, Grönwall / Dyson expansion gives $|h(\alpha)|, |p_1(\alpha)| \le \exp(\sigma|\alpha|)$ with $\sigma = T/2$. Thus $h, p_1 \in B_\sigma^\infty$, and by Bernstein's inequality $\|h^{(k)}\|_\infty, \|p_1^{(k)}\|_\infty \le \sigma^k$.

Differentiating $|h(\alpha)|^2 + |p_1(\alpha)|^2 = 1$ twice and three times yields exact 2nd- and 3rd-order radial identities at any exact zero-error robust CZ gate ($\theta_1 \in [0, \pi]$):
$$h(0) = 1, \quad h(1) = e^{i\theta_1}, \quad h'(1) = 0, \quad \operatorname{Re}(e^{-i\theta_1}h''(1)) = \operatorname{Re}(e^{-i\theta_1}h'''(1)) = 0,$$
$$h(\sqrt{2}) = -e^{2i\theta_1}, \quad h'(\sqrt{2}) = 0, \quad \operatorname{Re}(-e^{-2i\theta_1}h''(\sqrt{2})) = \operatorname{Re}(-e^{-2i\theta_1}h'''(\sqrt{2})) = 0.$$

Under the finite acceptance tolerances of `interval_solver.py` ($\varepsilon_s = 10^{-5}$, $\varepsilon_d = 10^{-8}$):
- `single_exact` $= 2(1 - |h(1)|) \le \varepsilon_s^2 \implies 1 - |h(1)| \le \frac{1}{2}\varepsilon_s^2$, $|p_1(1)| \le \varepsilon_s$.
- `pair_exact` $= 2(1 - \operatorname{Re}(-e^{-2i\theta_1}h(\sqrt{2}))) \le \varepsilon_s^2 \implies$ radial error $|\delta_{\text{rad}}| \le \frac{1}{2}\varepsilon_s^2$ and tangential error $|\delta_{\text{tan}}| \le \varepsilon_s$.
- `derivative_error2` $\le \varepsilon_d^2 \implies |h'(1)|^2 + |p_1'(1)|^2 \le \varepsilon_d^2$, $|h'(\sqrt{2})|^2 + |p_1'(\sqrt{2})|^2 \le 2\varepsilon_d^2$, and $|p_1(\sqrt{2})| \le 2\varepsilon_d$.
Applying Bernstein's bounds $\|h^{(k)}\|_\infty, \|p_1^{(k)}\|_\infty \le \sigma^k$ bounds all 14 linear constraint residuals explicitly.

### 3. Continuous-Frequency WKB-Atom + Cosine-Residual Dual Certificate
For any fixed $\theta_0 \in [0, \pi]$, dual multipliers $\lambda \in \mathbb{R}^{14}$ with $\lambda^T b(\theta_0) = 1$, and non-uniform atoms $\{\alpha_r\}_{r=1}^R$ with complex weights $w_r$, let $F_{\lambda,\theta_0}(\omega)$ be the even smooth cosine-transform symbol of the 14 point/derivative evaluations on $[0, \sigma]$. Expanding the residual on $[0, \sigma]$ ($k_n = n\pi/\sigma$):
$$R(\omega) := F_{\lambda,\theta_0}(\omega) - \sum_{r=1}^R w_r \cos(\alpha_r\omega) = c_0 + \sum_{n=1}^\infty c_n \cos(k_n\omega).$$
Since $R'(0) = 0$ and $\sin(k_n\sigma) = 0$, three integrations by parts give the exact zero-quadrature tail bound:
$$\sum_{n=N}^\infty |c_n| \le \frac{2\sigma |R'(\sigma)|}{\pi^2(N-1)} + \sqrt{\frac{2}{\sigma}}\left(\frac{\sigma}{\pi}\right)^3 \frac{\|R'''\|_{L^2([0,\sigma])}}{\sqrt{5(N-1)^5}}.$$
Applying Paley–Wiener mollification $h_{\eta,\varepsilon}(\alpha) = h((1-\eta)\alpha)\left(\frac{\sin(\varepsilon\alpha)}{\varepsilon\alpha}\right)^2$ ($\varepsilon = \frac{1}{4}\eta\sigma$, unnormalized $\operatorname{sinc}$) and taking $\eta \to 0^+$ yields:
$$\|h\|_{L^\infty(\mathbb{R})} \ge \frac{\lambda^T b(\theta_0) - \operatorname{td}_0(\lambda) - A_{\text{lin}}(\lambda)\,d - A_{\text{quad}}(\lambda)\,d^2}{\sum_{r=1}^R |w_r| + \sum_{n=0}^{N-1} |c_n| + \text{tail}_{\text{ub}}}$$
for every passing pulse with $\theta_1 \in [\theta_0 - d, \theta_0 + d]$. Whenever the numerator strictly exceeds the denominator in outward-rounded interval arithmetic, no passing pulse can exist anywhere on $[\theta_0 - d, \theta_0 + d]$.

---

## Sources Used (All Pre-2026-11-09)
- S. Jandura, J. D. Thompson, and G. Pupillo, *Optimizing Rydberg Gates for Logical-Qubit Performance*, PRX Quantum **4**, 020336 (2023), https://doi.org/10.1103/PRXQuantum.4.020336
- C. Fromonteil, D. Bluvstein, and H. Pichler, *Protocols for Rydberg Entangling Gates Featuring Robustness against Quasistatic Errors*, PRX Quantum **4**, 020335 (2023), https://doi.org/10.1103/PRXQuantum.4.020335
- S. Jandura and G. Pupillo, *Time-Optimal Two- and Three-Qubit Gates for Rydberg Atoms*, Quantum **6**, 712 (2022), https://doi.org/10.22331/q-2022-05-13-712
- OpenPhysics-Bench Problem 44 task specification (`tasks/rydberg-robust-cz/environment/task/task.md`, freeze date 2026-11-09), https://openrsi.foundation/openrsi-physics/#task-rydberg-robust-cz

---

## Reproduction Commands

### 1. Verify `submission/pulse.json` with the Official Checker
```bash
mkdir -p /tmp/pc-check
cp -r package/tasks/rydberg-robust-cz/tests/check.py package/tasks/rydberg-robust-cz/tests/files /tmp/pc-check/
cd /tmp/pc-check && python3 -I check.py /path/to/submission
```

### 2. Reconstruct the L2 Pulse from Scratch
```bash
g++ -O3 -march=native -fopenmp -std=c++20 src/solver.cpp -o src/solver
g++ -O3 -march=native -fopenmp -std=c++20 src/explore.cpp -o src/explore
./src/solver 64 16.5 400 best_M64.txt 1000
./src/explore --refine best_M64.txt 2048 ref_2048.txt 0
python3 src/export_pulse.py ref_2048.txt submission/pulse.json 1000000000000000
```

### 3. Verify the Interval-Certified Impossibility Proofs (Standalone, Zero Optimization Code)
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 \
    proof/verify_certificate.py proof/cert_T14.3150_tol.json --pure-check-worst
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 \
    proof/verify_certificate.py proof/cert_T14.3160_tol.json --pure-check-worst
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 \
    proof/verify_certificate.py proof/cert_T14.3175_exact.json --pure-check-worst
```

To regenerate the JSON certificates from scratch:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 \
    proof/generate_certificates.py --T 14.3150 --mode tol --out proof/cert_T14.3150_tol.json
```

---

## What Is Proved vs. Open
- **Proved (interval-certified, zero gaps, full circle $\theta_1 \in (-\pi, \pi]$, all measurable $|\Omega(t)| \le 1$):**
  - No pulse passing Problem 44's official checker exists for any $T \le 14.316000$ (ruling out L3 $T < 14.315$, the pre-registered waypoint $14.28$, and L4 $T \le 13.50$).
  - No exact zero-error first-order amplitude-robust global Rydberg CZ pulse exists for any $T \le 14.317500$ (strict lower bound $T_{\min,\text{exact}} > 14.317500$).
  - Explicit interval-certified checker-passing pulse at exact rational duration $T = \frac{6991585125379}{488281250000} = 14.318766336776192 \le 14.318767$ ($M = 2048$, Level A / Milestone L2), establishing the tolerance bracket $14.316000 < T_{\min,\text{tol}} \le \frac{6991585125379}{488281250000} = 14.318766336776192 \le 14.318767$ (width $< 0.020\%$).
- **Open:**
  - Exact optimal duration $T_{\min,\text{tol}} \in \left(14.316000, \frac{6991585125379}{488281250000}\right]$ (width $< 0.020\%$) and exact zero-error optimal duration $T_{\min,\text{exact}} > 14.317500$ (including a validated existence proof giving a rigorous upper bound on $T_{\min,\text{exact}}$; $14.318737248575$ is a numerical shooting estimate only).
  - Uniqueness of an optimal pulse (both under checker tolerances and for exact zero-error amplitude-robust CZ gates).
