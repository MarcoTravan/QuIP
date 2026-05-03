#!/usr/bin/env python3
"""
plot_rho_scan.py — QuIP Paper I companion figure (Remark 6.5)

Reads the nine full_dm_results*.json files produced by
quip_hartree_full.py (BCC sublattice ball R=2, N=65 nodes, 184 edges,
target congestions <rho> in {0.10, 0.20, 0.27, 0.31, 0.43, 0.57,
0.61, 0.67, 0.75}) and produces a two-panel figure summarising the
scan:

  Left panel  : rho_max vs <rho>, with a shaded band marking the
                empirically observed representation-specific
                saturation range [0.868, 0.875] across the 9 runs
                on the chosen 8-dimensional density-matrix
                representation.  This is NOT a structural prediction
                of the framework; the only structural ceiling is
                rho_crit = 1.

  Right panel : MTP throughput gain (%) over the uniform baseline,
                vs <rho>, on a log-y axis. Shows the smooth
                monotonic decrease as the uniform baseline
                approaches the representation-specific saturated
                state.

Output: fig_rho_scan.pdf  (vector, publication-quality)

Repository: https://github.com/MarcoTravan/QuIP
"""

import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ---------------------------------------------------------------------
#  Load all JSON results
# ---------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
pattern = os.path.join(HERE, "full_dm_results*.json")
files = sorted(glob.glob(pattern))

if not files:
    raise FileNotFoundError(
        f"No full_dm_results*.json found in {HERE}. "
        "Run quip_hartree_full.py first to generate them."
    )

records = []
for f in files:
    with open(f, "r") as fh:
        d = json.load(fh)
    # Each file is keyed by R (string); pick the smallest R present.
    R_key = sorted(d.keys(), key=int)[0]
    rec = d[R_key]
    records.append({
        "rho_target": rec["rho_avg_target"],
        "rho_mean":   rec["congestion_stats"]["mean"],
        "rho_max":    rec["congestion_stats"]["max"],
        "rho_std":    rec["congestion_stats"]["std"],
        "J_uni":      rec["J_uniform"],
        "J_best":     rec["J_best"],
        "gain_pct":   rec["gain_pct"],
        "N":          rec["N"],
        "edges":      rec["n_edges"],
        "R":          int(R_key),
    })

# Sort by target rho for a clean line
records.sort(key=lambda r: r["rho_target"])

rho   = np.array([r["rho_target"] for r in records])
rmax  = np.array([r["rho_max"]    for r in records])
gain  = np.array([r["gain_pct"]   for r in records])

# Sanity: confirm all runs share the same lattice
N_set    = sorted({r["N"]     for r in records})
R_set    = sorted({r["R"]     for r in records})
edge_set = sorted({r["edges"] for r in records})
if len(N_set) != 1 or len(R_set) != 1 or len(edge_set) != 1:
    print("WARNING: heterogeneous lattices in the scan:",
          f"R={R_set} N={N_set} edges={edge_set}")

# ---------------------------------------------------------------------
#  Constants for guides
# ---------------------------------------------------------------------
RHO_BAND_LO = 0.868   # empirical lower edge of representation-specific
RHO_BAND_HI = 0.875   #   saturation range observed across the 9 runs
RHO_CRIT    = 1.0     # structural ceiling

# ---------------------------------------------------------------------
#  Figure
# ---------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.4, 3.4))

# ---- Left: rho_max vs <rho> ----------------------------------------
axL.axhspan(RHO_BAND_LO, RHO_BAND_HI, color="darkorange", alpha=0.18,
            label=r"observed $\rho_{\mathrm{max}}\in[0.868,\,0.875]$"
                  "\n(representation-specific)")
axL.axhline(RHO_CRIT, color="gray", linestyle="--", linewidth=0.8,
            label=r"$\rho_{\mathrm{crit}} = 1$ (structural ceiling)")
axL.plot(rho, rmax, "o-", color="navy", linewidth=1.5,
         markersize=6, label=r"$\rho_{\mathrm{max}}$ (Hartree)")
axL.set_xlabel(r"target $\langle\rho\rangle$", fontsize=11)
axL.set_ylabel(r"maximum congestion $\rho_{\mathrm{max}}$",
               fontsize=11)
axL.set_xlim(0.0, 0.85)
axL.set_ylim(0.0, 1.05)
axL.xaxis.set_major_locator(MultipleLocator(0.2))
axL.yaxis.set_major_locator(MultipleLocator(0.25))
axL.legend(loc="lower right", fontsize=9, framealpha=0.9)
axL.set_title(r"Maximum congestion across runs",
              fontsize=10, pad=6)

# ---- Right: gain% vs <rho> -----------------------------------------
axR.semilogy(rho, gain, "s-", color="indianred", linewidth=1.5,
             markersize=6, label="MTP gain over uniform")
axR.set_xlabel(r"target $\langle\rho\rangle$", fontsize=11)
axR.set_ylabel(r"MTP gain over uniform baseline (\%)",
               fontsize=11)
axR.set_xlim(0.0, 0.85)
axR.xaxis.set_major_locator(MultipleLocator(0.2))
axR.legend(loc="upper right", fontsize=9, framealpha=0.9)
axR.set_title(r"MTP gain vs target $\langle\rho\rangle$",
              fontsize=10, pad=6)
axR.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.5)

# ---- Common annotation ---------------------------------------------
fig.suptitle(
    rf"QuIP Hartree $\rho$-scan: BCC ball $R=2$, "
    rf"$N={N_set[0]}$ nodes, {edge_set[0]} edges, "
    rf"{len(rho)} target congestions",
    fontsize=10, y=1.02
)

fig.tight_layout()

# ---------------------------------------------------------------------
#  Save
# ---------------------------------------------------------------------
outpath = os.path.join(HERE, "fig_rho_scan.pdf")
fig.savefig(outpath, dpi=300, bbox_inches="tight")
print(f"Saved: {outpath}")
print(f"  {len(rho)} target congestions: {rho.tolist()}")
print(f"  rho_max range:    [{rmax.min():.4f}, {rmax.max():.4f}]")
print(f"  empirical band:   [{RHO_BAND_LO:.4f}, {RHO_BAND_HI:.4f}]"
      "  (representation-specific)")
print(f"  gain range:       [{gain.min():.1f}%, {gain.max():.1f}%]")
