import numpy as np
import matplotlib.pyplot as plt


import scienceplots
plt.style.use(["science", "notebook"])

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "mathtext.fontset": "cm",

    "axes.linewidth": 1.4,
    "axes.labelsize": 28,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.labelsize": 26,
    "ytick.labelsize": 26,

    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,

    "xtick.major.size": 5,
    "ytick.major.size": 5,
})


files = ["FN_vs_rate.txt", "FT_vs_rate.txt", "FGUT_vs_rate.txt"]



colors = ["red", "black", "blue"]
markers = ["o", "*", "s"]
linestyles = ["--", "-", "-."]
markersizes = [9, 11, 9]

steps = [3, 7, 7]


xmax = [150, 500, 500]
ymax = [0.4, 0.8, 2.0]

xticks = [
    [0, 50, 100, 150],
    [0, 100, 200, 300, 400, 500],
    [0, 100, 200, 300, 400, 500]
]

yticks = [
    [0, 0.1, 0.2, 0.3, 0.4],
    [0, 0.2, 0.4, 0.6, 0.8],
    [0, 0.5, 1.0, 1.5, 2.0]
]

opt_color = "#2a9d8f"




fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, ax in enumerate(axes):

    data = np.loadtxt(files[i])
    data = data[np.argsort(data[:, 0])]
    x, y = data[:, 0], data[:, 1]
    
    

    k = np.argmax(y)
    x_opt, y_opt = x[k], y[k]



    ax.plot(x, y, linestyles[i],
            color=colors[i], linewidth=2.0, alpha=1.0)

    ax.plot(x[::steps[i]], y[::steps[i]], markers[i],
        color=colors[i], markersize=markersizes[i], markeredgewidth=1.2)


    ax.vlines(x_opt, 0, y_opt,
              linestyles=":", linewidth=2.5, color=opt_color)

    ax.plot(x_opt, y_opt, "*",
            color=opt_color, markersize=20, zorder=5)



    ax.set_xlim(0, xmax[i])
    ax.set_ylim(0, ymax[i])
    ax.set_xticks(xticks[i])
    ax.set_yticks(yticks[i])

    ax.grid(False)




plt.tight_layout()
plt.savefig("Fig2.pdf")
plt.savefig("Fig2.png", dpi=300)
plt.show()
