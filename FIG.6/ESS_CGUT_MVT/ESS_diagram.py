import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import scienceplots

plt.style.use(["science"])
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

tag = "NB"          # B, P, NB
heur = "CGUT"       # GUT, CGUT
mvt = "MVT"         # MVT, MVTexp


data = np.loadtxt("Invasion_results_" + mvt + "_" + heur + "_" + tag + ".txt", ndmin=2)

Ef = np.round(data[:, 0], 6)
Es = np.round(data[:, 1], 6)
Ef_values = np.unique(Ef)
Es_values = np.unique(Es)



def invades(diff, se):
    limit = max(2 * se, 1e-4)
    if diff > limit:
        return 1
    if diff < -limit:
        return -1
    return 0

outcome = []
for row in data:
    h = invades(row[7], row[8])
    m = invades(row[10], row[11])
    if h == -1 and m == 1:
        outcome.append(1)       # only MVT is ESS
    elif h == 1 and m == -1:
        outcome.append(2)       # only the heuristic is ESS
    elif h == -1 and m == -1:
        outcome.append(3)       # bistability
    elif h == 1 and m == 1:
        outcome.append(4)       # coexistence
    else:
        outcome.append(0)       # neutral
outcome = np.array(outcome)


colour_of = {1: 0, 2: 1, 3: 2, 4: 3, 0: 4}

grid = np.full((len(Es_values), len(Ef_values)), np.nan)
for k in range(len(data)):
    i = list(Es_values).index(Es[k])
    j = list(Ef_values).index(Ef[k])
    grid[i, j] = colour_of[outcome[k]]


colors = ["#0000ff", "#ff0000", "#008000"] 

fig, ax = plt.subplots(figsize=(5.6, 3.8))

ax.pcolormesh(Ef_values, Es_values, np.ma.masked_invalid(grid),
              cmap=ListedColormap(colors), vmin=-0.5, vmax=4.5,
              shading="nearest", rasterized=True)
              
ax.set_xlim(Ef_values.min(), Ef_values.max())
ax.set_ylim(Es_values.min(), Es_values.max())
ax.set_xticks([0, 10, 20])
ax.set_yticks([])
ax.set_box_aspect(1)
ax.grid(False)
ax.tick_params(top=False, right=False)

name = "ESS_" + mvt + "_" + heur + "_" + tag
fig.savefig(name + ".pdf", bbox_inches="tight")
fig.savefig(name + ".png", dpi=300, bbox_inches="tight")
plt.show()


