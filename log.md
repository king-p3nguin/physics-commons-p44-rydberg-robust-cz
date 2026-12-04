# Work Log — Physics Commons Problem 44 (`rydberg-robust-cz`)

Date: 2026-12-03

## 1. Setup & Task Package Inspection
- Fetched `https://openrsi.foundation/openrsi-physics/join.txt`, `data/commons.json`, `data/commons_founding.json`, and checked existing GitHub issues on `OpenRSI-Foundation/physics-commons` (zero prior submissions for Problem 44).
- Downloaded the Problem 44 task package (`README.md`, `environment/*`, `tests/*`; intentionally excluded `solution/`) from `OpenPhysics-Bench/openphysics-bench` (`tasks/rydberg-robust-cz/`).
- Copied `tests/check.py` and `tests/files/` to `/tmp/pc-check/` and verified baseline execution on `example.json` (`valid: false`, `elapsed_seconds: 0.033`).
- Verified scoring rubric alignment between `environment/task/task.md`, `tests/check.py`, and `tests/judge.py` (`points: "anchors"`): standalone `check.py` reports raw OPB anchor scores (`L2 = 30.0`, `L3 = 30 + 70g`, `L4 = 100.0`), which `judge.py` rescales deterministically via `anchor_points()` to `task.md`'s reported scale (`L2 = 20.0`, `L3 = min(50, 20 + 80g)`, `L4 = 100.0`; e.g., waypoint `T = 14.28` maps `33.0061 -> 23.435543`).

## 2. Exact Mathematical Reductions
1. **Unit-amplitude theorem (zero drift):** Because $H(t)$ is homogeneous of degree 1 in $\Omega(t)$ (no detuning/drift), arc-length reparameterization $ds = |\Omega(t)|\,dt$ maps any measurable control $|\Omega(t)| \le 1$ of duration $T$ to a unit-modulus control $|\tilde{\Omega}(s)| = 1$ with identical final states and first-order amplitude derivatives and duration $T_{\text{eff}} = \int_0^T |\Omega(t)|\,dt \le T$.
2. **Exact antisymmetric-error cancellation:** In the $\{|11\rangle, |W\rangle, |D\rangle\}$ basis, $\frac{\partial H_{11}}{\partial e_-}\psi_W(t) = \frac{\Omega^*(t)}{\sqrt{2}} c_{11}(t)|D\rangle$ and $H_{11}(0)|D\rangle = 0$, giving $D_{-,D}(T) = \sqrt{2}\,c_{r1}(T)$ identically. Any zero-leakage nominal gate automatically cancels antisymmetric amplitude errors $e_1 - e_2$ to first order, and in `interval_solver.py` the finite derivative norm bound $\|y[7:10]\| \le \varepsilon_d = 10^{-8}$ implies the tightened leakage bound $|p_1(\sqrt{2})| \le 2\varepsilon_d = 2\times 10^{-8}$.
3. **Exact two-system reduction:** All 13 complex components of `interval_solver.py` reduce to two 2-level systems driven by couplings $\alpha = 1$ and $\alpha = \sqrt{2}$, with closed-form segment propagators $G_k(\alpha)$ and derivatives $G_k'(\alpha)$. Verified against `interval_solver.py` on a random 10-segment unequal-dt variable-amplitude pulse to max component error `1.27e-16`.
4. **Constraint count:** 14 smooth real residuals representing 11 independent constraints (5 nominal CZ + 6 first-order amplitude robustness).

## 3. Global Pulse Optimization & Landscape Exploration
All code compiled with `g++ -O3 -march=native -fopenmp -std=c++20` and run on a 20-core CPU host.

- **`src/solver.cpp`** (dual Levenberg–Marquardt + tangent predictor-corrector continuation):
  - Analytical Jacobian verified against central finite differences (`max_err_phi = 2.74e-9`, `max_err_dt = 3.49e-9`).
  - `M = 64`, `T_start = 16.5`, 400 diverse starts: 397/400 converged initially; best continued down to `T = 14.34869932` (`state_err2 = 8.91e-30`, `deriv = 1.65e-15`).
- **`src/explore.cpp`** (refinement & direct fixed-$T$ searches):
  - Upsampled and continued incumbent branch across segment counts:
    - `M = 64`: `T = 14.34869932`
    - `M = 256`: `T = 14.3205924854`
    - `M = 512`: `T = 14.3192009453`
    - `M = 1024`: `T = 14.3188532244`
    - `M = 2048`: `T = 14.3187663368` (`state_err2 = 1.00e-26`, `deriv = 6.07e-15`)
    - Exact $O(1/M^2)$ scaling: $(T_M - T_\infty) M^2 \approx 121.6$, extrapolating to $T_\infty \approx 14.318737$.
  - Direct fixed-$T$ searches (`M = 64`, 3,000 starts each at `T = 14.20, 13.50, 12.50, 11.00`; variable-$dt$ `M = 16, 24, 32`, 5,000 starts each at `T = 14.20, 13.50`): `0` valid pulses found.
- **`src/deep_search.cpp`** (Augmented Lagrangian with free $T$, `M = 64`, 2,000 starts):
  - 839/2000 converged. Distinct local minima found: `14.348689` (785 hits), `14.7783` (20 hits), `15.9195` (26 hits), `18.1325` (1 hit), `18.7597` (7 hits).
- **`src/mega_search.cpp`** (variable-$dt$ free-$T$ ALM for `K = 12, 20, 32`, 1,000 starts each; 500k Pontryagin shots):
  - `K = 12` best `T = 15.379945` (7 active segments), `K = 20` best `T = 14.849675`, `K = 32` best `T = 14.840380`. Zero pulses below `14.32`.
- **`src/pmp_backward.cpp` & `src/pmp_deep.cpp`** (exact 12D continuous-time Backward Pontryagin Maximum Principle shooting):
  - Verified exact mapping from terminal multipliers $\nu \in S^{10}$ to costates $\Lambda(T)$ (max diff `6.51e-18`), conserved switching modulus `|S(t)| = 0.53947332`, and 12-digit numerical shooting convergence to the continuum extremal estimate **`T* ≈ 14.318737248575`** (`norm2 = 7.31e-20` at `N = 4096`; numerical shooting estimate only, not a validated interval existence proof).
  - Unconstrained 15,000-start scan over `T in [7.60, 15.00]`: 3,006 exact hits, falling into only two extremals: **`T = 14.3187372511`** (2,611 hits, spontaneously breaking time-reversal symmetry) and **`T = 14.7388862497`** (395 hits, time-reversal symmetric $\phi(T-t) = -\phi(t)$).
  - Clamped 3,000-start scan over `T in [7.60, 14.30]` (including adaptive-step small-$|S|$ starts): `0/3000` hits; all top 15 closest trajectories pressed against `T = 14.30000` with `norm2 = 1.031e-4` matching $(|S|\Delta T)^2$.
- **`src/symmetry_and_homotopy.cpp`** (`M = 96`, 200–300 starts each):
  - Symmetry submanifolds: Odd $\phi(T-t) = -\phi(t) \implies 14.7563$ (`14.7389` continuum); 2-lobe periodic+shift $\implies 15.2656$; Even & 3-lobe $\implies$ none $\le 18$.
  - Constraint ablation: Non-robust CZ `7.6119`; CZ + phase-robust only `9.7537`; CZ + $|11\rangle$-robust only `9.8732`; CZ + $|10\rangle$-robust only `11.7239`; CZ + pop-robust only `12.0106`; Full robust CZ `14.3320`.
- **`src/homotopy_hunt.cpp`**:
  - Coupling-ratio homotopy from $\alpha_0 \in \{1.15, 1.25, 1.333, 1.50, 1.667, 1.85, 2.00, 2.50\} \to \sqrt{2}$ (`M = 128`, 120 starts each): every surviving branch converged to `T = 14.32617` (`14.3187` continuum).
  - `M = 256` extreme-diversity search (500 starts: high winding $W \in [-15,15]$, sharp $\pi$-jumps, high-frequency sine, random blocks): 500/500 converged to `T = 14.320603`.

## 4. Official Checker Verification of Final Pulse (`submission/pulse.json`)
- Exported `ref_2048.txt` (`M = 2048`, `Q = 10^15`) to `submission/pulse.json` (`98 KiB <= 1 MiB`) via `src/export_pulse.py`.
- Ran `cd /tmp/pc-check && python3 -I check.py /path/to/submission | tee check_output.txt`:
  - `valid: true`, `level: "A"`, `milestone: "L2"`, `score: 30.0` (mapped to `20.0` by `judge.py`)
  - `duration_exact`: `6991585125379/488281250000` (`14.318766336776192`)
  - `state_error2_upper`: `7.989230835202983e-30` (tolerance `<= 1e-10`)
  - `derivative_norm_upper`: `2.1459666960279914e-13` (tolerance `<= 1e-8`)
  - `infidelity_upper`: `4.9483812176729464e-30` (tolerance `<= 1e-10`)
  - `enclosure_width`: `6.105843169891542e-56` (tolerance `<= 1e-12`)
  - `elapsed_seconds`: `12.52`

## 5. Rigorous Paley–Wiener Impossibility Proof & Interval Certification
- Formulated the return amplitude $h(\alpha) = \langle 0 | U_\alpha(T) | 0 \rangle$ as an even entire function in the Bernstein space $B_\sigma^\infty$ ($\sigma = T/2$, $\|h\|_{L^\infty(\mathbb{R})} \le 1$) satisfying 14 linear Hermite constraints at $\alpha \in \{0, 1, \sqrt{2}\}$ (including the 2nd and 3rd radial derivative identities $\operatorname{Re}(e^{-i\theta_1}h''(1)) = \operatorname{Re}(e^{-i\theta_1}h'''(1)) = 0$ and $\operatorname{Re}(-e^{-2i\theta_1}h''(\sqrt{2})) = \operatorname{Re}(-e^{-2i\theta_1}h'''(\sqrt{2})) = 0$ derived by differentiating $|h(\alpha)|^2 + |p_1(\alpha)|^2 = 1$).
- Constructed a continuous-frequency WKB Dirac-atom + $L = \sigma$ cosine-residual dual witness family with zero-quadrature analytic $O(1/N)$ and $O(1/N^{5/2})$ tail bounds, exact radial/tangential checker-tolerance drops, and exact quadratic phase-Lipschitz covering over $\theta_1 \in [0, \pi]$ (covering $(-\pi, \pi]$ by exact conjugation symmetry $\Omega \mapsto \Omega^*$).
- Built standalone certificate generator `proof/generate_certificates.py` and independent 30-digit outward-rounded `mpmath.iv` verifier `proof/verify_certificate.py`.
- Verification results recorded in `proof/verification_output.txt`:
  - `proof/cert_T14.3150_tol.json` (`2.46 MiB`, 501 witnesses, 17.8s): `[-0.14580252*pi, +1.00025576*pi]`, `max_gap = -2.088e-6 rad < 0`, `Min IV LB = 1.002169887 > 1.0` (pure 35-digit zero-float64 worst witness: `1.002169887`, `tv_width = 1.614e-24`).
  - `proof/cert_T14.3160_tol.json` (`4.18 MiB`, 578 witnesses, 26.8s): `[-0.14578872*pi, +1.00025564*pi]`, `max_gap = -9.958e-7 rad < 0`, `Min IV LB = 1.001050789 > 1.0` (pure 35-digit zero-float64 worst witness: `1.001050789`, `tv_width = 2.130e-24`).
  - `proof/cert_T14.3175_exact.json` (`4.26 MiB`, 573 witnesses, 27.4s): `[-0.14576989*pi, +1.00025788*pi]`, `max_gap = -9.556e-7 rad < 0`, `Min IV LB = 1.000969841 > 1.0` (pure 35-digit zero-float64 worst witness: `1.000969841`, `tv_width = 2.061e-24`).

## 6. Revision Notes (2026-12-04)
- Addressed Physics Commons #90 maintainer review points in `README.md` and `log.md` (`submission/pulse.json` and `proof/` unchanged):
  1. Explicitly labeled `14.318737248575` as a numerical continuous-time shooting estimate (not a validated existence proof), removed the unproved exact upper endpoint `<= 14.318737248575` and `0.00864%` bracket, and stated only the proved strict lower bound `T_min,exact > 14.317500`.
  2. Explicitly marked both optimal duration (`T_min,tol`, `T_min,exact`) and uniqueness of an optimal pulse as open, and expressed the tolerance-bracket upper endpoint using the exact checker-certified rational duration `6991585125379/488281250000 = 14.318766336776192` (upward-rounded `<= 14.318767`) instead of a truncated decimal.
