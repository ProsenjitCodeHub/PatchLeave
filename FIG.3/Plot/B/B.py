import numpy as np
import matplotlib.pyplot as plt

import scienceplots
plt.style.use(['science', 'notebook', 'grid'])


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 23,
    "axes.labelsize": 23,
    "xtick.labelsize": 23,
    "ytick.labelsize": 23,
    "figure.figsize": (7,6),
    "axes.linewidth": 1.2,
})

# =========================
# FILES
# =========================
files = [
    "FT_intake_vs_F_B.txt",
    "FN_intake_vs_F_B.txt",
    "FGUT_intake_vs_F_B.txt",
    "FMVT_intake_vs_F_B.txt"
]

# =========================
# STYLES
# =========================
colors = ['black', 'red', 'blue', 'green']
markers = ['*', 'o', 's', '^']
linestyles = ['-', '--', '-.', ':']

# small x-offsets to reduce overlap
offsets = [-0.03, -0.01, 0.01, 0.03]

plt.figure()

# =========================
# LOOP OVER DATASETS
# =========================
for i in range(len(files)):

    # load data
    data = np.loadtxt(files[i])

    F = data[:,0]
    intake = data[:,1]

    # remove nonpositive values
    mask = intake > 0
    F = F[mask]
    intake = intake[mask]

    # log transform
    logF = np.log(F)
    logI = np.log(intake)

    # fitting region
    mask_fit = (F >= 3) & (F <= 15)

    # fallback if too few points
    if np.sum(mask_fit) < 2:
        mask_fit = np.ones_like(F, dtype=bool)

    # linear fit in log-log
    coeffs, cov = np.polyfit(
        logF[mask_fit],
        logI[mask_fit],
        1,
        cov=True
    )

    slope = coeffs[0]

    alpha = -slope
    alpha_std = np.sqrt(cov[0,0])

    print(f"Dataset {i+1}: alpha = {alpha:.3f} ± {alpha_std:.3f}")

    # fitted line
    fit_line = coeffs[0]*logF + coeffs[1]

    idx = np.argsort(logF)

    # shift slightly for visibility
    logF_shift = logF + offsets[i]

    # =========================
    # DATA POINTS
    # =========================
    plt.plot(
        logF_shift,
        logI,
        marker=markers[i],
        linestyle='None',
        color=colors[i],
        markersize=7,
        markeredgewidth=1.2
    )

    # =========================
    # FITTED LINE + LEGEND
    # =========================
    plt.plot(
        logF_shift[idx],
        fit_line[idx],
        linestyle=linestyles[i],
        color=colors[i],
        linewidth=2,
        label=rf"$\alpha={alpha:.2f}\pm{alpha_std:.2f}$"
    )

# =========================
# LABELS
# =========================
plt.xlabel(r"$\log(N_{fp})$")
plt.ylabel(r"$\log(rate)$")

# =========================
# LEGEND
# =========================
plt.legend(
    frameon=False,
    fontsize=23
)


plt.grid(False)

plt.tight_layout()

# =========================
# SAVE
# =========================
plt.savefig("B.png", dpi=300)

plt.show()