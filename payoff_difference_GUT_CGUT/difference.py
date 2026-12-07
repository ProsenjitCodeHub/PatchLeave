
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize, ListedColormap
from matplotlib.cm import ScalarMappable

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


# ============================================================
# Parameters
# ============================================================

distributions = ["B", "P", "NB"]

titles = [
    "Binomial",
    "Poisson",
    "Negative binomial"
]

N_RUNS = 10

GAMMA = 0.4


negative_strength = 0.08


# ============================================================
# Read data and calculate differences
# ============================================================

differences = []
F_values = []
Es_values = []
standard_errors = []

for dist in distributions:

    gut = np.loadtxt(
        "optimal_TGUT_matrix_" + dist + ".txt",
        ndmin=2
    )

    cgut = np.loadtxt(
        "optimal_TCGUT_matrix_" + dist + ".txt",
        ndmin=2
    )


    F = np.unique(gut[:, 0])
    Es = np.unique(gut[:, 1])


    diff = np.full((len(Es), len(F)), np.nan)
    se = np.full((len(Es), len(F)), np.nan)

    for i in range(len(Es)):

        for j in range(len(F)):

            # Find matching parameter values
            gut_row = gut[
                np.isclose(gut[:, 0], F[j]) &
                np.isclose(gut[:, 1], Es[i])
            ]

            cgut_row = cgut[
                np.isclose(cgut[:, 0], F[j]) &
                np.isclose(cgut[:, 1], Es[i])
            ]

            if len(gut_row) > 0 and len(cgut_row) > 0:

                gut_rate = gut_row[0, 5]
                cgut_rate = cgut_row[0, 5]

                gut_std = gut_row[0, 6]
                cgut_std = cgut_row[0, 6]

                # Difference in optimal energy gain rates
                diff[i, j] = gut_rate - cgut_rate

                # Standard error of difference
                se[i, j] = np.sqrt(
                    gut_std**2 + cgut_std**2
                ) / np.sqrt(N_RUNS)

    differences.append(diff)
    standard_errors.append(se)

    F_values.append(F)
    Es_values.append(Es)


# ============================================================
# Color scale
# ============================================================

min_diff = min(np.nanmin(d) for d in differences)
max_diff = max(np.nanmax(d) for d in differences)

print("Minimum difference =", min_diff)
print("Maximum difference =", max_diff)

negative_limit = abs(min(min_diff, -1e-12))
positive_limit = max(max_diff, 1e-12)


# ============================================================
# Transform differences for plotting
# ============================================================

plot_differences = []

for diff in differences:

    plot_diff = np.full_like(diff, np.nan)

    positive = diff >= 0
    negative = diff < 0

    plot_diff[positive] = (
        diff[positive] / positive_limit
    ) ** GAMMA

    plot_diff[negative] = -negative_strength * (
        -diff[negative] / negative_limit
    ) ** GAMMA

    plot_differences.append(plot_diff)


# ============================================================
# Colormap
# ============================================================

cmap = plt.get_cmap("RdBu_r").copy()

# Missing values shown in light grey
cmap.set_bad("lightgray")

norm = Normalize(
    vmin=-1,
    vmax=1
)


# ============================================================
# Plot heat maps
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.4),
    sharey=True,
    constrained_layout=True
)

for n in range(3):

    ax = axes[n]

    F = F_values[n]
    Es = Es_values[n]

    diff = plot_differences[n]

    mesh = ax.pcolormesh(
        F,
        Es,
        np.ma.masked_invalid(diff),
        cmap=cmap,
        norm=norm,
        shading="gouraud",
        edgecolors="none",
        linewidth=0,
        rasterized=True
    )

    # Linear axes
    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.grid(False)
    ax.minorticks_off()

    ax.set_xlabel(r"$F$")

    ax.set_title(
        "(" + "abc"[n] + ") " + titles[n]
    )

    # Statistical information
    original_diff = differences[n]
    se = standard_errors[n]

    significant = np.sum(
        np.isfinite(original_diff) &
        np.isfinite(se) &
        (np.abs(original_diff) >= 2 * se)
    )

    total = np.sum(np.isfinite(original_diff))

    print(
        titles[n],
        ": significant in",
        significant,
        "of",
        total,
        "environments"
    )


axes[0].set_ylabel(r"$E^{\rm ser}$")


# ============================================================
# Colorbar
# ============================================================

ticks = np.array([
    0.000,
    0.001,
    0.004,
    0.010,
    0.020,
    0.040
])

ticks = ticks[ticks <= positive_limit]


tick_positions = (ticks / positive_limit) ** GAMMA


positive_cmap = plt.get_cmap("RdBu_r")(
    np.linspace(0.5, 1.0, 256)
)



positive_cmap = ListedColormap(positive_cmap)


positive_mappable = ScalarMappable(
    norm=Normalize(vmin=0, vmax=1),
    cmap=positive_cmap
)

cb = fig.colorbar(
    positive_mappable,
    ax=axes,
    shrink=0.9,
    pad=0.02,
    ticks=tick_positions
)

cb.ax.set_yticklabels([
    f"{value:.3f}" for value in ticks
])

cb.set_label(
    r"$\bar{E}_{\rm GUT}^{*}-\bar{E}_{\rm CGUT}^{*}$",
    fontsize=14,
    labelpad=12
)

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
