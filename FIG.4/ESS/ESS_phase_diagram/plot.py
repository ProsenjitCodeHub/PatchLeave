import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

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


data = np.loadtxt("MVT_GUT_P.txt") 

Ef = np.unique(data[:, 0])
Es = np.unique(data[:, 1])

Z = np.zeros((len(Es), len(Ef)))

for row in data:
    i = np.searchsorted(Es, row[1])
    j = np.searchsorted(Ef, row[0])
    Z[i, j] = row[2]


cmap = ListedColormap(["red", "green", "blue"])
norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)

fig, ax = plt.subplots(figsize=(5, 5))

ax.pcolormesh(Ef, Es, Z, cmap=cmap, norm=norm,
              shading="nearest")

ax.set_xlabel(r"$F$", fontsize=16)
ax.set_ylabel(r"$E^{\rm ser}$", fontsize=16)

ax.set_xlim(0.1, 20)
ax.set_ylim(0.1, 1)

ax.set_xticks([0.1, 10, 20])
ax.set_yticks([0.1, 0.5, 1])

ax.set_box_aspect(1)
ax.tick_params(direction="in", labelsize=14)

         
plt.show()
