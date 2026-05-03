#!/usr/bin/env python3
"""
newton_limit_check.py
=====================

Verify that the QuIP rho field equation reproduces the Newtonian potential
Phi = -G_QuIP M/r in the weak-field limit, using the CORRECTED Ricci scalar
result R_lin = +2 alpha Delta rho.

Field equation (linearised, c = ell = 1, long-wavelength limit):
    Delta rho = -(pi / alpha^2) rho_m

Outside a localised mass distribution, in INFINITE space:
    rho(r) = M / (4 alpha^2 r)
    Phi(r) = -alpha * rho(r) = -G_QuIP M / r,   G_QuIP = 1/(4 alpha)

On a FINITE domain [0, R_max] with Dirichlet BC rho(R_max) = 0:
    rho(r) = (M / (4 alpha^2)) * (1/r - 1/R_max)
    Phi(r) = -G_QuIP M/r + G_QuIP M / R_max
           = -G_QuIP M/r + C   (constant boundary offset)

The right way to extract G_QuIP is therefore to fit Phi(r) = -G M/r + C
with TWO parameters and read off G from the slope, not from Phi(r) * r.

Run with:  python3 newton_limit_check.py
Requires:  numpy, scipy
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


ALPHA = 2 * np.pi - 0.5


def solve_radial_poisson(r, source, alpha):
    """Solve Δρ = -(π/α²) ρ_m on a radial grid with Dirichlet BC at R_max."""
    n = len(r)
    h = r[1] - r[0]

    main = np.zeros(n)
    upper = np.zeros(n - 1)
    lower = np.zeros(n - 1)

    for i in range(1, n - 1):
        r_plus  = (r[i] + r[i+1]) / 2
        r_minus = (r[i] + r[i-1]) / 2
        upper[i]   = r_plus**2  / (r[i]**2 * h**2)
        lower[i-1] = r_minus**2 / (r[i]**2 * h**2)
        main[i] = -(r_plus**2 + r_minus**2) / (r[i]**2 * h**2)

    main[0] = 1.0
    upper[0] = -1.0
    main[-1] = 1.0

    L = diags([lower, main, upper], [-1, 0, 1], format='csr')

    rhs = -(np.pi / alpha**2) * source.copy()
    rhs[0] = 0.0
    rhs[-1] = 0.0

    rho = spsolve(L, rhs)
    return rho


def main():
    alpha = ALPHA
    G_QuIP_expected = 1.0 / (4 * alpha)

    print("=" * 72)
    print("NEWTONIAN LIMIT VERIFICATION")
    print("=" * 72)
    print()
    print(f"  alpha = 2π - 1/2     = {alpha:.6f}")
    print(f"  G_QuIP = 1/(4α)      = {G_QuIP_expected:.6f}")
    print(f"  G_QuIP = 1/(8π - 2)  = {1.0 / (8*np.pi - 2):.6f}")
    print(f"  ell = 1, c = 1 (natural units)")
    print()

    # Mass distribution
    R_max = 100.0
    n = 4000
    r = np.linspace(0.05, R_max, n)
    h = r[1] - r[0]

    sigma_m = 2.0
    M = 1.0
    rho_m = (M / ((2*np.pi*sigma_m**2)**(3/2))) * np.exp(-r**2 / (2*sigma_m**2))

    M_check = np.sum(rho_m * 4 * np.pi * r**2 * h)
    print(f"STEP 1: Mass distribution (Gaussian, σ = {sigma_m}, M = {M})")
    print("-" * 72)
    print(f"  Total mass: target = {M}, integrated = {M_check:.6f}")
    print()

    print("STEP 2: Solve Δρ = -(π/α²) ρ_m")
    print("-" * 72)
    rho = solve_radial_poisson(r, rho_m, alpha)
    print(f"  ρ(0)        = {rho[0]:.6e}")
    print(f"  ρ(R_max/2)  = {rho[n//2]:.6e}")
    print(f"  ρ(R_max-1)  = {rho[-2]:.6e}")
    print()

    # ------------------------------------------------------------------
    # Test 1: Compare against finite-domain analytic ρ(r) = (M/(4α²))(1/r - 1/R_max)
    # ------------------------------------------------------------------
    print("STEP 3a: Compare against FINITE-DOMAIN analytic")
    print("         ρ(r) = (M/(4α²)) · (1/r - 1/R_max)")
    print("-" * 72)

    mask = (r > 5*sigma_m) & (r < R_max - 20)
    r_outside = r[mask]
    rho_outside = rho[mask]

    rho_finite_analytic = (M / (4 * alpha**2)) * (1/r_outside - 1/R_max)
    rel_err_finite = np.abs(rho_outside - rho_finite_analytic) / np.abs(rho_finite_analytic)
    max_err_finite = np.max(rel_err_finite)
    mean_err_finite = np.mean(rel_err_finite)

    print(f"  Mean rel. error vs finite-domain analytic: {mean_err_finite:.4%}")
    print(f"  Max  rel. error vs finite-domain analytic: {max_err_finite:.4%}")
    if max_err_finite < 0.001:
        print("  ✓ PASS: numerical solution matches finite-domain analytic")
        print("    to <0.1% — confirms the discretisation is accurate.")
    elif max_err_finite < 0.01:
        print("  ✓ MARGINAL: within 1% (refine grid for tighter agreement)")
    else:
        print("  ✗ Discretisation error larger than expected")
    print()

    # ------------------------------------------------------------------
    # Test 2: Two-parameter fit Phi(r) = -G M / r + C
    # ------------------------------------------------------------------
    print("STEP 3b: Extract G_QuIP via two-parameter fit Φ(r) = -GM/r + C")
    print("-" * 72)

    Phi = -alpha * rho
    Phi_outside = Phi[mask]

    # Linear regression: Phi = a*(1/r) + b   with  a = -G*M, b = C
    # Solve via lstsq on design matrix [1/r, 1]
    X = np.column_stack([1.0 / r_outside, np.ones_like(r_outside)])
    coeffs, residuals, rank, sv = np.linalg.lstsq(X, Phi_outside, rcond=None)
    a, b = coeffs

    G_eff = -a / M
    C_eff = b

    print(f"  Fit: Φ(r) = ({a:.6f}) / r + ({b:.6e})")
    print(f"  => G_eff = -a/M = {G_eff:.6f}")
    print(f"  => C     =  b   = {C_eff:.6e}")
    print(f"  Expected boundary correction C = G_QuIP M / R_max = "
          f"{G_QuIP_expected * M / R_max:.6e}")
    print()

    rel_err_G = abs(G_eff - G_QuIP_expected) / G_QuIP_expected
    rel_err_C = abs(C_eff - G_QuIP_expected * M / R_max) / abs(G_QuIP_expected * M / R_max)

    print(f"  G_eff      = {G_eff:.6f}")
    print(f"  G_QuIP     = {G_QuIP_expected:.6f}")
    print(f"  Relative error in G: {rel_err_G:.4%}")
    print(f"  Relative error in C: {rel_err_C:.4%}")
    print()

    if rel_err_G < 0.01:
        print("  ✓ PASS: Newtonian limit recovered with G_QuIP = 1/(4α)")
        print("    to <1%, after proper handling of finite-domain BC.")
    elif rel_err_G < 0.05:
        print("  ✓ MARGINAL: within 5%")
    else:
        print("  ✗ FAIL: G_eff significantly off")
    print()

    # ------------------------------------------------------------------
    # Test 3: Show the corrected Phi residual (Phi - C) ~ -GM/r
    # ------------------------------------------------------------------
    print("STEP 3c: Diagnostic — (Φ_numerical − C) × r should be ≈ −G M = "
          f"{-G_eff * M:.6f}")
    print("-" * 72)
    print(f"  {'r':>10s}  {'Φ − C':>14s}  {'(Φ − C) × r':>16s}")
    sample_indices = [int(len(r_outside)*p) for p in [0.05, 0.25, 0.5, 0.75, 0.95]]
    for i in sample_indices:
        Phi_corr = Phi_outside[i] - C_eff
        Phi_r = Phi_corr * r_outside[i]
        print(f"  {r_outside[i]:10.3f}  {Phi_corr:14.6e}  {Phi_r:16.6e}")
    print()
    print("  These should all be ≈ -G_eff M, confirming the 1/r fall-off")
    print("  after subtracting the boundary offset.")
    print()

    print("=" * 72)


if __name__ == "__main__":
    main()