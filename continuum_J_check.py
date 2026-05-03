#!/usr/bin/env python3
"""
continuum_J_check.py
====================

Numerical verification of the continuum limit of the QuIP throughput functional
on the E_8 lattice.

Discrete:
    J_ell = (1/2) sum_x sum_n=1..240  kappa(x, x + ell d_n)^2
where d_n are the 240 root vectors of E_8.

Analytic (Appendix F, eq. F-J-continuum-final):
    J_infty = (1/v_0) integral d^8x [120 kappa_0^2 - 90 alpha^2 ell^2 kappa_0^4 |grad rho|^2]
where kappa_0 = 1/(1 + 2 alpha rho).

This script:
  1. Generates the 240 E_8 root vectors.
  2. Verifies the second-moment identity sum_n d_n^a d_n^b = 60 delta^ab.
  3. For a chosen test profile rho(x), evaluates J_ell on a single site
     and the analytic integrand, and compares them at small ell.

Reference: Appendix F of QuIP Paper I.
Run with:  python3 continuum_J_check.py
Requires:  numpy
"""

import numpy as np


# -----------------------------------------------------------------------
# E_8 root system
# -----------------------------------------------------------------------
def generate_e8_roots():
    """
    Generate the 240 root vectors of E_8.

    Two families:
      - Type 1: ±e_i ± e_j   (1 ≤ i < j ≤ 8)         → 112 vectors
      - Type 2: (1/2)(±1, ±1, ±1, ±1, ±1, ±1, ±1, ±1) with even number of minuses
                                                        → 128 vectors
    Total: 240.
    Each root has |d|^2 = 2.
    """
    roots = []

    # Type 1
    for i in range(8):
        for j in range(i+1, 8):
            for s1 in (+1, -1):
                for s2 in (+1, -1):
                    v = np.zeros(8)
                    v[i] = s1
                    v[j] = s2
                    roots.append(v)

    # Type 2
    for k in range(256):
        signs = np.array([(1 - 2*((k >> b) & 1)) for b in range(8)], dtype=float)
        # Even number of -1's
        if np.sum(signs == -1) % 2 == 0:
            roots.append(signs / 2.0)

    R = np.array(roots)
    assert R.shape == (240, 8), f"got {R.shape}"
    norms_sq = np.sum(R**2, axis=1)
    assert np.allclose(norms_sq, 2.0), "all roots must have |d|^2 = 2"
    return R


def verify_second_moment(roots):
    """sum_n d_n^a d_n^b = 60 delta^ab"""
    M2 = np.einsum('na,nb->ab', roots, roots)
    expected = 60 * np.eye(8)
    err = np.max(np.abs(M2 - expected))
    print(f"  Second-moment identity check: max |M2 - 60·I| = {err:.2e}")
    if err < 1e-10:
        print("  ✓ PASS: sum_n d_n^a d_n^b = 60 δ^ab verified")
    else:
        print("  ✗ FAIL: second-moment identity does not match")
    return err < 1e-10


def verify_first_moment(roots):
    """sum_n d_n^a = 0  (centrosymmetry)"""
    M1 = np.sum(roots, axis=0)
    err = np.max(np.abs(M1))
    print(f"  First-moment (centrosymmetry) check: max |M1| = {err:.2e}")
    if err < 1e-10:
        print("  ✓ PASS: sum_n d_n^a = 0 verified")
    else:
        print("  ✗ FAIL: first moment does not vanish")
    return err < 1e-10


def verify_fourth_moment_isotropy(roots):
    """
    sum_n d_n^a d_n^b d_n^c d_n^d should be a totally symmetric tensor
    that is isotropic (built from delta's only) — this is the special
    property of E_8 used in Theorem 6.1.
    """
    M4 = np.einsum('na,nb,nc,nd->abcd', roots, roots, roots, roots)
    # M4 should equal C * (δ^ab δ^cd + δ^ac δ^bd + δ^ad δ^bc) for some constant C
    delta = np.eye(8)
    iso = (np.einsum('ab,cd->abcd', delta, delta)
         + np.einsum('ac,bd->abcd', delta, delta)
         + np.einsum('ad,bc->abcd', delta, delta))
    # Fit C from the (1,1,1,1) component
    C = M4[0, 0, 0, 0] / 3
    err = np.max(np.abs(M4 - C * iso))
    print(f"  Fourth-moment isotropy: prefactor C = {C:.4f}, "
          f"residual = {err:.2e}")
    if err < 1e-10:
        print(f"  ✓ PASS: M4 = {C:.0f} · (δδ + δδ + δδ) (isotropic)")
        return True
    else:
        print("  ✗ FAIL: M4 is not isotropic")
        return False


# -----------------------------------------------------------------------
# Test profile and discrete throughput
# -----------------------------------------------------------------------
def kappa(rho, alpha=2*np.pi - 0.5):
    return 1.0 / (1.0 + 2*alpha*rho)


def kappa_pair(rho_i, rho_j, alpha=2*np.pi - 0.5):
    """Link permeability with both endpoint contributions."""
    return 1.0 / (1.0 + alpha*(rho_i + rho_j))


def discrete_J_at_site(x, rho_func, roots, ell, alpha=2*np.pi - 0.5):
    """
    Compute (1/2) sum_n kappa(x, x + ell d_n)^2 at a single site x.

    This is the contribution to J_ell from the 240 links emanating from x.
    """
    total = 0.0
    rho_x = rho_func(x)
    for d in roots:
        rho_y = rho_func(x + ell*d)
        kappa_link = kappa_pair(rho_x, rho_y, alpha)
        total += kappa_link**2
    return 0.5 * total


def analytic_J_at_site(x, rho_func, ell, alpha=2*np.pi - 0.5,
                       rho_grad=None, rho_lap=None, h=1e-5):
    """
    Compute the analytic prediction for the discrete sum at site x,
    from eq. (F-sum-n) before integration:

        J_site = 120 kappa_0^2(x)
               - 30 alpha ell^2 kappa_0^3(x) Delta(rho)(x)
               + 90 alpha^2 ell^2 kappa_0^4(x) |grad rho|^2(x)
               + O(ell^3)

    The (1/2) factor for double-counting is already included via 240/2 = 120.
    """
    rho_x = rho_func(x)
    k0 = kappa(rho_x, alpha)

    # Numerical gradient and laplacian if not provided
    if rho_grad is None:
        rho_grad = np.zeros(8)
        for a in range(8):
            xp = x.copy(); xp[a] += h
            xm = x.copy(); xm[a] -= h
            rho_grad[a] = (rho_func(xp) - rho_func(xm)) / (2*h)
    if rho_lap is None:
        rho_lap = 0.0
        for a in range(8):
            xp = x.copy(); xp[a] += h
            xm = x.copy(); xm[a] -= h
            rho_lap += (rho_func(xp) - 2*rho_x + rho_func(xm)) / h**2

    grad_sq = np.sum(rho_grad**2)

    return (120 * k0**2
            - 30 * alpha * ell**2 * k0**3 * rho_lap
            + 90 * alpha**2 * ell**2 * k0**4 * grad_sq)


# -----------------------------------------------------------------------
# Test profiles
# -----------------------------------------------------------------------
def gaussian_profile(width=1.0, amplitude=0.05):
    """rho(x) = A exp(-|x|^2 / (2 sigma^2))"""
    def rho(x):
        return amplitude * np.exp(-np.sum(x**2) / (2*width**2))
    return rho


def quadratic_profile(amplitude=0.01):
    """rho(x) = A * x_0^2  (constant gradient and laplacian for analytic check)"""
    def rho(x):
        return amplitude * x[0]**2
    return rho


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    alpha = 2*np.pi - 0.5

    print("=" * 72)
    print("CONTINUUM LIMIT OF THE THROUGHPUT FUNCTIONAL ON E_8")
    print("=" * 72)
    print()

    # Step 1: generate E_8 roots and verify moment identities
    print("STEP 1: Generate E_8 root system and verify moment identities")
    print("-" * 72)
    roots = generate_e8_roots()
    print(f"  Generated {len(roots)} root vectors (expected 240)")
    verify_first_moment(roots)
    verify_second_moment(roots)
    verify_fourth_moment_isotropy(roots)
    print()

    # Step 2: verify discrete vs analytic at a test point with shrinking ell
    print("STEP 2: Discrete vs analytic, shrinking ell")
    print("-" * 72)
    print(f"  Test profile: gaussian, amplitude=0.05, width=1.0")
    print(f"  alpha = 2π - 1/2 = {alpha:.6f}")
    print()
    rho_func = gaussian_profile(width=1.0, amplitude=0.05)
    x_test = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    print(f"  Test site x = {x_test}")
    print(f"  rho(x) = {rho_func(x_test):.6e}")
    print(f"  kappa_0(x) = {kappa(rho_func(x_test), alpha):.6e}")
    print()
    print(f"  {'ell':>10s}  {'J_discrete':>16s}  {'J_analytic':>16s}  "
          f"{'rel.err.':>12s}")

    for ell in [0.1, 0.05, 0.02, 0.01, 0.005]:
        J_disc = discrete_J_at_site(x_test, rho_func, roots, ell, alpha)
        J_anal = analytic_J_at_site(x_test, rho_func, ell, alpha)
        rel_err = abs(J_disc - J_anal) / abs(J_anal)
        print(f"  {ell:10.4f}  {J_disc:16.10f}  {J_anal:16.10f}  "
              f"{rel_err:12.2e}")

    print()
    print("  Expected: relative error → 0 as ell → 0 with rate O(ell^2),")
    print("  i.e. error should drop by factor of ~4 each time ell halves.")
    print()

    # Step 3: convergence rate
    print("STEP 3: Verify O(ell^4) leading correction (rate test)")
    print("-" * 72)
    print()
    print("  The discrepancy should scale as ell^4 (the next non-vanishing")
    print("  order beyond ell^2):")
    print()

    ells = [0.04, 0.02, 0.01, 0.005, 0.0025]
    diffs = []
    for ell in ells:
        J_disc = discrete_J_at_site(x_test, rho_func, roots, ell, alpha)
        J_anal = analytic_J_at_site(x_test, rho_func, ell, alpha)
        diffs.append(abs(J_disc - J_anal))

    print(f"  {'ell':>10s}  {'|J_disc - J_anal|':>20s}  {'ratio':>10s}")
    for i, (ell, d) in enumerate(zip(ells, diffs)):
        if i == 0:
            print(f"  {ell:10.4f}  {d:20.6e}  {'-':>10s}")
        else:
            ratio = diffs[i-1] / diffs[i]
            # Halving ell, expecting factor of 16 = 2^4
            print(f"  {ell:10.4f}  {d:20.6e}  {ratio:10.2f}")

    print()
    print("  Expected ratio: ~16 (= 2^4) for O(ell^4) leading correction.")
    print()
    print("=" * 72)


if __name__ == "__main__":
    main()