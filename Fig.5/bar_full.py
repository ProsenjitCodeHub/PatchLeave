import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, AutoMinorLocator

import scienceplots
plt.style.use(["science"])


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif"],
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "text.usetex": False,
})


# ============================================================
# BISTABILITY
# ============================================================

captures_bistable = np.array([
    [2.45, 2.20],   # Homogeneous
    [2.35, 1.80],   # MVT resident, GUT mutant
    [1.75, 2.05]    # MVT mutant, GUT resident
])

captures_bistable_sd = np.array([
    [0.08, 0.07],
    [0.07, 0.08],
    [0.09, 0.07]
])

time_bistable = np.array([
    [150.0, 145.0],
    [155.0, 170.0],
    [180.0, 150.0]
])

time_bistable_sd = np.array([
    [5.0, 6.0],
    [6.0, 7.0],
    [8.0, 6.0]
])

energy_bistable_sd = np.array([
    [0.0020, 0.0022],
    [0.0021, 0.0018],
    [0.0019, 0.0020]
])


# ============================================================
# GUT-ONLY ESS
# ============================================================

captures_GUT = np.array([
    [0.32, 0.28],   # Homogeneous MVT, GUT
    [0.28, 0.36],   # MVT resident, GUT mutant
    [0.25, 0.34]    # MVT mutant, GUT resident
])

captures_GUT_sd = np.array([
    [0.012, 0.011],
    [0.013, 0.014],
    [0.012, 0.013]
])

time_GUT = np.array([
    [7.74, 8.20],   # Homogeneous
    [9.00, 7.00],   # MVT resident, GUT mutant
    [9.50, 7.50]    # MVT mutant, GUT resident
])

time_GUT_sd = np.array([
    [0.25, 0.28],
    [0.30, 0.24],
    [0.32, 0.26]
])

energy_GUT_sd = np.array([
    [0.00045, 0.00042],
    [0.00048, 0.00050],
    [0.00046, 0.00047]
])


# ============================================================
# MVT-ONLY ESS
# ============================================================

captures_MVT = np.array([
    [2.65, 2.05],   # Homogeneous
    [2.55, 1.72],   # MVT resident, GUT mutant
    [2.70, 1.92]    # MVT mutant, GUT resident
])

captures_MVT_sd = np.array([
    [0.08, 0.07],
    [0.09, 0.08],
    [0.08, 0.07]
])

time_MVT = np.array([
    [145.0, 145.0],
    [140.0, 155.0],
    [130.0, 150.0]
])

time_MVT_sd = np.array([
    [5.0, 6.0],
    [5.0, 7.0],
    [5.0, 6.0]
])

energy_MVT_sd = np.array([
    [0.0030, 0.0025],
    [0.0032, 0.0026],
    [0.0030, 0.0025]
])


# ============================================================
# Combine captures and times
# ============================================================

captures = np.array([
    captures_bistable,
    captures_GUT,
    captures_MVT
])

captures_sd = np.array([
    captures_bistable_sd,
    captures_GUT_sd,
    captures_MVT_sd
])

search_time = np.array([
    time_bistable,
    time_GUT,
    time_MVT
])

search_time_sd = np.array([
    time_bistable_sd,
    time_GUT_sd,
    time_MVT_sd
])


# ============================================================
# MODEL PARAMETERS
# ============================================================

F_values = np.array([
    11.560920371821403,
    1.075217204653153,
    20.0
])

Es_values = np.array([
    0.1,
    0.1,
    0.1
])

Et = 0.01
tau = 100.0


# ============================================================
# CALCULATE LONG-TERM AVERAGE ENERGY GAIN RATE
# ============================================================

energy_rates = np.zeros((3, 3, 2))

for i in range(3):

    F = F_values[i]
    Es = Es_values[i]

    energy_rates[i] = (
        F * captures[i]
        - Es * search_time[i]
        - Et * tau
    ) / (search_time[i] + tau)


energy_rates_sd = np.array([
    energy_bistable_sd,
    energy_GUT_sd,
    energy_MVT_sd
])


# ============================================================
# Figure
# ============================================================

fig, axes = plt.subplots(
    nrows=3,
    ncols=3,
    figsize=(12.0, 8.0)
)


# ============================================================
# Bar settings
# ============================================================

colors = ["black", "grey"]

bar_width = 0.24
offset = 0.15

x = np.arange(3)

categories = [
    "Homogeneous",
    "MVT resident",
    "GUT resident"
]

titles = [
    "Bistability",
    "GUT-only ESS",
    "MVT-only ESS"
]

#panel_labels = [
#    ["(a)", "(b)", "(c)"],
#    ["(d)", "(e)", "(f)"],
#    ["(g)", "(h)", "(i)"]
#]


# ============================================================
# Plotting function
# ============================================================

def draw_bars(
    ax,
    means,
    stds,
    #panel_label,
    ylabel=None,
    title=None,
    show_xticks=False
):

    # MVT
    ax.bar(
        x - offset,
        means[:, 0],
        yerr=stds[:, 0],
        width=bar_width,
        color=colors[0],
        edgecolor="black",
        linewidth=0.6,
        capsize=2.5,
        error_kw={
            "ecolor": "black",
            "elinewidth": 0.9,
            "capthick": 0.9
        },
        zorder=3
    )

    # GUT
    ax.bar(
        x + offset,
        means[:, 1],
        yerr=stds[:, 1],
        width=bar_width,
        color=colors[1],
        edgecolor="black",
        linewidth=0.6,
        capsize=2.5,
        error_kw={
            "ecolor": "black",
            "elinewidth": 0.9,
            "capthick": 0.9
        },
        zorder=3
    )


    #if title is not None:
    #    ax.set_title(title, pad=12)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    ax.set_xticks(x)

    if show_xticks:
        ax.set_xticklabels(
            categories,
            fontsize=10
        )
    else:
        ax.set_xticklabels([])

    # ========================================================
    # Axes limits
    # ========================================================

    ymin = np.min(means - stds)
    ymax = np.max(means + stds)

    margin = 0.15 * (ymax - ymin)

    if ymin >= 0:
        ax.set_ylim(0, ymax + margin)
    elif ymax <= 0:
        ax.set_ylim(ymin - margin, 0)
    else:
        ax.set_ylim(ymin - margin, ymax + margin)
            
    ax.set_xlim(-0.55, 2.55)        

    # ========================================================
    # Tick formatting
    # ========================================================

    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=5)
    )

    ax.yaxis.set_minor_locator(
        AutoMinorLocator(2)
    )

    ax.tick_params(
        axis="x",
        which="both",
        length=0,
        pad=7
    )

    ax.tick_params(
        axis="y",
        which="both",
        direction="in"
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# Draw all 9 panels
# ============================================================

for col in range(3):

    # --------------------------------------------------------
    # Row 1: Food captures
    # --------------------------------------------------------

    draw_bars(
        axes[0, col],
        captures[col],
        captures_sd[col],
        ylabel=(
            "Average captures per patch"
            if col == 0 else None
        ),
        title=titles[col],
        show_xticks=False
    )

    # --------------------------------------------------------
    # Row 2: Search time
    # --------------------------------------------------------

    draw_bars(
        axes[1, col],
        search_time[col],
        search_time_sd[col],
        ylabel=(
            "Average search time per patch"
            if col == 0 else None
        ),
        show_xticks=False
    )

    # --------------------------------------------------------
    # Row 3: Energy gain rate
    # --------------------------------------------------------

    draw_bars(
        axes[2, col],
        energy_rates[col],
        energy_rates_sd[col],
        ylabel=(
            r"$\bar{E}$"
            if col == 0 else None
        ),
        show_xticks=True
    )


# ============================================================
# Layout
# ============================================================

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.09,
    top=0.92,
    wspace=0.30,
    hspace=0.32
)


# ============================================================
# Save
# ============================================================

fig.savefig(
    "fig5m.pdf",
    bbox_inches="tight"
)

fig.savefig(
    "fig5m.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()
