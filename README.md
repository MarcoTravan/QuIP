# QuIP Paper I: Foundations and Gravity — Companion Code

Numerical and symbolic verification scripts supporting:

> M. Travan, *Quantum Information Permeability: Foundations and Gravity* (Paper I)

## Verification scripts

| Script | What it verifies | Paper reference |
|--------|-----------------|-----------------|
| `p7_born_rule.py` | Born rule emergence from Haar measure on S^(2n-1) restricted to the QuIP fibre. Analytical + Monte Carlo verification of Gleason's theorem conditions. | §4.3 (Born rule), Appendix C (Emergent QM detailed proofs) |
| `quip_hartree_full.py` | Full density-matrix Hartree optimisation of the throughput functional J with octonionic (dim=8) jump operators and GKSL channel structure. Verifies MTP stationarity on a BCC sublattice ball (R=2, N=65 nodes, 184 edges). Outputs nine `full_dm_results*.json` files (one per target ⟨ρ⟩ in {0.10, 0.20, 0.27, 0.31, 0.43, 0.57, 0.61, 0.67, 0.75}). | §6.1 Remark on the Hartree fixed-point ansatz |
| `e8_summary.py` | E_8 root system (240 roots), Cartan matrix, F4 Cartan orthogonality, and lattice properties used in the continuum limit argument. | Appendix B (ρ-dynamics, E_8 continuum limit) |
| `ricci_biconformal.py` | Symbolic (sympy) + numerical verification of the Ricci tensor for the biconformal metric. Confirms: trace-free Ricci identity, Laplacian cancellation in the trace-free projection, Ricci component formulae, and the null contraction identity. 20 random configurations, all errors < 10⁻¹⁵. | §6.2 (Trace and trace-free assembly), Appendix E (Trace-free Ricci) |
| `christoffel_ricci_check.py` | Symbolic Christoffel + Ricci-scalar derivation for the biconformal metric in static reduction. Confirms (with corrected coefficients): R = −Δκ + (3/2)\|∇κ\|²/κ in static form, R = +2α κ² Δρ − 2α² κ³ \|∇ρ\|² after substituting κ = 1/(1+2αρ), and R_lin = +2α Δρ in the linearised regime. | Appendix I (Einstein's equations as algebraic identity) |
| `continuum_J_check.py` | Numerical verification of the continuum limit of the throughput functional J_ℓ on the E_8 lattice. Generates the 240 E_8 root vectors, confirms the second-moment identity ∑_n d_n^a d_n^b = 60 δ^ab, and compares the discrete J_ℓ on a single site to the analytic integrand at small ℓ. | Appendix F (Discrete EFE derivation) |
| `newton_limit_check.py` | Verifies that the QuIP ρ-field equation reproduces the Newtonian potential Φ = −G_QuIP M/r in the weak-field limit, with G_QuIP = 1/(4α). Uses a finite-domain solve with Dirichlet boundary and extracts G_QuIP by a two-parameter fit Φ(r) = −G M/r + C (correctly handling the boundary offset). | Appendix I (Einstein's equations as algebraic identity) |
| `maxwell_fano_verify.py` | All twelve signed curl terms of the source-free Maxwell evolution equations from the Fano algebra structure constants, with split equation (Faraday RIGHT, Ampère LEFT) and B_y = −φ₆. Also verifies: bicycle-wheel states for all three propagation directions, in-phase E/B projections, Poynting vector for both polarisations, constant null energy–momentum tensor T^μν = k^μ k^ν, and (+,+,−) spatial cross-product pattern. No external dependencies. | §7 (Source-free Maxwell from Fano algebra), Appendix L (Maxwell derivation) |

## Figure-generation scripts

| Script | Output | Paper reference |
|--------|--------|-----------------|
| `plot_permeability.py` | `fig_permeability.pdf` — the permeability curve κ(ρ) = 1/(1+2αρ) in the isotropic limit, with α = 2π − 1/2; annotates the structural ceiling ρ_crit = 1 and the saturation floor κ_sat = 1/(4π) ≈ 0.080. | Figure 2 (§3.3, Maximum Throughput Principle) |
| `plot_rho_scan.py` | `fig_rho_scan.pdf` — two-panel summary of the Hartree ρ-scan: (left) maximum congestion ρ_max across the nine runs against the target ⟨ρ⟩, with the empirically observed representation-specific saturation band [0.868, 0.875] shaded and the structural ceiling ρ_crit = 1 marked; (right) MTP gain over the uniform baseline (log-y) against target ⟨ρ⟩. Reads the nine `full_dm_results*.json` files. | Figure 3 (§6.1, Hartree fixed-point ansatz remark) |

## Data files

The nine `full_dm_results0.{10,20,27,31,43,57,61,67,75}.json` files are the
outputs of `quip_hartree_full.py` for the corresponding target ⟨ρ⟩ values;
`plot_rho_scan.py` reads these to render `fig_rho_scan.pdf`.

## Requirements

- Python 3.8+
- NumPy
- SciPy
- SymPy (for `ricci_biconformal.py` and `christoffel_ricci_check.py`)
- Matplotlib (for `plot_permeability.py` and `plot_rho_scan.py`)

`maxwell_fano_verify.py` has no dependencies beyond the Python standard library.

## Usage

Each script is self-contained and can be run directly:

```bash
# Verification scripts
python p7_born_rule.py
python quip_hartree_full.py
python e8_summary.py
python ricci_biconformal.py
python christoffel_ricci_check.py
python continuum_J_check.py
python newton_limit_check.py
python maxwell_fano_verify.py

# Figure-generation scripts
python plot_permeability.py            # writes fig_permeability.pdf
python plot_rho_scan.py                # writes fig_rho_scan.pdf
```
