import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import scienceplots
plt.style.use(["science"])


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif"],
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "text.usetex": False,
})

dists = ["B", "P", "NB"]
titles = ["(a) Binomial", "(b) Poisson", "(c) Negative binomial"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, constrained_layout=True)

for n in range(3):
    gut = np.loadtxt("optimal_TGUT_matrix_" + dists[n] + ".txt")
    cgut = np.loadtxt("optimal_TCGUT_matrix_" + dists[n] + ".txt")


    gut = gut[np.lexsort((gut[:, 1], gut[:, 0]))]
    cgut = cgut[np.lexsort((cgut[:, 1], cgut[:, 0]))]

    Ef = np.unique(gut[:, 0])
    Es = np.unique(gut[:, 1])


    diff = (gut[:, 5] - cgut[:, 5]).reshape(len(Ef), len(Es)).T

    im = axes[n].pcolormesh(Ef, Es, diff, cmap="Reds",
                            norm=PowerNorm(gamma=0.4, vmin=0, vmax=0.045),
                            shading="gouraud")
    axes[n].set_title(titles[n])
    axes[n].set_xlabel(r"$F$")

axes[0].set_ylabel(r"$E^{\rm ser}$")
#fig.colorbar(im, ax=axes, label=r"$\bar{E}^*_{\rm GUT} - \bar{E}^*_{\rm CGUT}$")


# ============================================================
# Save and show
# ============================================================

fig.savefig(
    "GUT_minus_CGUT_heatmaps.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "GUT_minus_CGUT_heatmaps.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

