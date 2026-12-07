import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm

import scienceplots
plt.style.use(['science', 'notebook'])

# =========================================================
# LOAD DATA
# =========================================================

data = np.loadtxt("Invasion_results_FT_NB.txt")

Ef = data[:,0]
Es = data[:,1]

outcome = data[:,4]

# =========================================================
# REMOVE NEUTRAL REGIME
# =========================================================

mask = outcome != 4

Ef = Ef[mask]
Es = Es[mask]
outcome = outcome[mask]

# =========================================================
# REMAP OUTCOMES
# =========================================================

# 1 -> FMVT stable
# 2 -> FT stable
# 3 -> coexistence
# 5 -> bistability

mapped = np.zeros_like(outcome)

mapped[outcome == 1] = 0
mapped[outcome == 2] = 1
mapped[outcome == 3] = 2
mapped[outcome == 5] = 3

# =========================================================
# UNIQUE VALUES
# =========================================================

Ef_vals = np.unique(Ef)
Es_vals = np.unique(Es)

Ef_vals = np.sort(Ef_vals)
Es_vals = np.sort(Es_vals)

# =========================================================
# CREATE GRID
# =========================================================

Z = np.zeros((len(Es_vals), len(Ef_vals)))

for k in range(len(Ef)):

    ef = Ef[k]
    es = Es[k]

    out = mapped[k]

    i = np.where(Es_vals == es)[0][0]
    j = np.where(Ef_vals == ef)[0][0]

    Z[i, j] = out

# =========================================================
# COLORMAP
# =========================================================

colors = [
    "green",    # 0 = FMVT stable
    "red",      # 1 = FT stable
    "yellow",   # 2 = coexistence
    "blue"      # 3 = bistability
]

cmap = ListedColormap(colors)

bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]

norm = BoundaryNorm(bounds, cmap.N)

# =========================================================
# PLOT
# =========================================================

fig, ax = plt.subplots(figsize=(8,6))

mesh = ax.pcolormesh(
    Ef_vals,
    Es_vals,
    Z,
    cmap=cmap,
    norm=norm,
    shading='nearest'
)

# =========================================================
# LOG AXES
# =========================================================

ax.set_xscale("log")
ax.set_yscale("log")

# =========================================================
# LABELS
# =========================================================

ax.set_xlabel(r"$E_f$", fontsize=18)
ax.set_ylabel(r"$E_s$", fontsize=18)

# =========================================================
# COLORBAR
# =========================================================

cbar = plt.colorbar(mesh)

cbar.set_ticks([0,1,2,3])

cbar.set_ticklabels([
    "FMVT stable",
    "FT stable",
    "Coexistence",
    "Bistability"
])

# =========================================================
# TICKS
# =========================================================

ax.tick_params(axis='both', labelsize=14)

# =========================================================
# LAYOUT
# =========================================================

plt.tight_layout()

plt.savefig(
    "Phase_diagram_NB_FT_vs_FMVT.png",
    dpi=300
)

plt.show()