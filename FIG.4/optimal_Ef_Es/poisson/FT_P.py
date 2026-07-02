

import numpy as np
from numba import njit, prange

import multiprocessing as mp

import time

# ===============
# PARAMETERS
# ===============

N1 = 100
N = 15
tau = 100
foragers_per_patch = 3

regrowth_time = 500

p = 0.01

L = N1 * N + (N1 - 1) * tau

Et = 0.01


steps = 100000
n_realizations = 10

# ===================
# PATCH POSITIONS
# ===================

patch_positions = np.zeros((N1*N1, 2), dtype=np.int32)
idx = 0
for i in range(N1):
    for j in range(N1):
        patch_positions[idx,0] = i * (N + tau)
        patch_positions[idx,1] = j * (N + tau)
        idx += 1

# ===========================
# NEIGHBOURS WITHIN PATCH
# ===========================

@njit
def patch_neighbours(x, y, x0, y0, N):

    neigh = np.zeros((4, 2), dtype=np.int32)

    if not (x0 <= x < x0 + N and y0 <= y < y0 + N):
        return neigh, 0

    lx = x - x0
    ly = y - y0

    neigh[0,0] = x0 + ((lx + 1) % N)
    neigh[0,1] = y

    neigh[1,0] = x0 + ((lx - 1) % N)
    neigh[1,1] = y

    neigh[2,0] = x
    neigh[2,1] = y0 + ((ly + 1) % N)

    neigh[3,0] = x
    neigh[3,1] = y0 + ((ly - 1) % N)

    return neigh, 4


# ===========================
# NEIGHBOURS PATCHES
# ===========================

@njit
def neighbour_patches(i, j, N1, N, tau):

    neigh = np.zeros((4, 2), dtype=np.int32)
    ps = N + tau

    neigh[0,0] = ((i + 1) % N1) * ps
    neigh[0,1] = j * ps

    neigh[1,0] = ((i - 1) % N1) * ps
    neigh[1,1] = j * ps

    neigh[2,0] = i * ps
    neigh[2,1] = ((j + 1) % N1) * ps

    neigh[3,0] = i * ps
    neigh[3,1] = ((j - 1) % N1) * ps

    return neigh


# =========================================================
# ONE STEP UPDATE
# =========================================================

@njit
def one_step_update(food_sites, food_present, forager,
                    food_timer, time_spent,
                    regrowth_time, T_leave,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent, Ef, Es):

    L = forager.shape[0]
    ps = N + tau

    new_forager = np.zeros_like(forager)
    new_time = np.zeros_like(time_spent)

    total_agents = 0
    for x in range(L):
        for y in range(L):
            if forager[x, y] > 0:
                total_agents += 1

    positions = np.empty((total_agents, 2), dtype=np.int32)

    idx = 0
    for x in range(L):
        for y in range(L):
            if forager[x, y] > 0:
                positions[idx,0] = x
                positions[idx,1] = y
                idx += 1

    np.random.shuffle(positions)

    for k in range(total_agents):

        x = positions[k,0]
        y = positions[k,1]

        agent = forager[x,y]
        forager[x,y] = -1

        x0 = (x // ps) * ps
        y0 = (y // ps) * ps

        i = x0 // ps
        j = y0 // ps

        nx, ny = x, y

        if time_spent[x,y] >= T_leave:

            patch_visits_agent[agent] += 1
            energy_agent[agent] -= Et * tau

            neigh = neighbour_patches(i, j, N1, N, tau)
            r = np.random.randint(4)

            px = neigh[r,0]
            py = neigh[r,1]

            nx = np.random.randint(px, px + N)
            ny = np.random.randint(py, py + N)

            new_time_val = 0

        else:

            neigh, count = patch_neighbours(x, y, x0, y0, N)

            if count > 0:
                moved = False
                for _ in range(count):
                    r = np.random.randint(count)
                    tx = neigh[r,0]
                    ty = neigh[r,1]

                    if new_forager[tx,ty] == 0:
                        nx, ny = tx, ty
                        moved = True
                        break

                if not moved:
                    nx, ny = x, y

            new_time_val = time_spent[x,y] + 1
            energy_agent[agent] -= Es

        if new_forager[nx,ny] == 0:

            new_forager[nx,ny] = agent
            new_time[nx,ny] = new_time_val

            if food_sites[nx,ny] == 1 and food_present[nx,ny] == 1:
                food_present[nx,ny] = 0
                food_timer[nx,ny] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef

        else:
            new_forager[x,y] = agent
            new_time[x,y] = time_spent[x,y] + 1

    forager[:,:] = new_forager
    time_spent[:,:] = new_time

    for x in range(L):
        for y in range(L):
            if food_timer[x,y] > 0:
                food_timer[x,y] -= 1
                if food_timer[x,y] == 0 and food_sites[x,y] == 1:
                    food_present[x,y] = 1


# =========================================================
# PARALLEL REALIZATIONS
# =========================================================

@njit
def run_parallel(T_leave, Ef, Es):

    results = np.zeros(n_realizations)

    for run in range(n_realizations):

        # independent RNG per thread
        np.random.seed(run + 1234)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        time_spent = np.zeros((L, L), dtype=np.int32)

        # initialize food
        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k,0]
            y0 = patch_positions[k,1]

            # F = np.random.binomial(N*N,p)

            lam = N * N * p # same mean
            F = np.random.poisson(lam)

            # mu = N * N * p
            # disp=1
            # p_nb = disp / (disp + mu)
            # F = np.random.negative_binomial(disp, p_nb)


            F = min(F, N*N)

            coords = np.empty((N*N, 2), dtype=np.int32)
            idx2 = 0
            for x in range(x0, x0+N):
                for y in range(y0, y0+N):
                    coords[idx2,0] = x
                    coords[idx2,1] = y
                    idx2 += 1

            if F > 0:
                chosen_idx = np.random.choice(coords.shape[0], F, replace=False)
                for ii in chosen_idx:
                    x = coords[ii,0]
                    y = coords[ii,1]
                    food_sites[x,y] = 1
                    food_present[x,y] = 1            

        # initialize agents
        agent_id = 1
        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k,0]
            y0 = patch_positions[k,1]

            for x in range(x0, x0+N):
                for y in range(y0, y0+N):
                    if agent_id <= N1*N1*foragers_per_patch:
                        forager[x,y] = agent_id
                        agent_id += 1

        num_agents = agent_id

        food_eaten_agent = np.zeros(num_agents)
        patch_visits_agent = np.zeros(num_agents)
        energy_agent = np.zeros(num_agents)

        # simulate
        for t in range(steps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, time_spent,
                            regrowth_time, T_leave,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent, Ef, Es)

        rates = (food_eaten_agent * Ef - Es * steps - Et*tau * patch_visits_agent) / (steps + tau * patch_visits_agent)

        results[run] = np.mean(rates[1:])

    return np.mean(results)


# =========================================================
# NEW PARALLEL FUNCTION OVER T
# =========================================================

@njit
def run_T_serial(T_values, Ef, Es):

    results = np.zeros(len(T_values))

    for i in range(len(T_values)):
        results[i] = run_parallel(T_values[i], Ef, Es)

    return results


# =========================================================
# WORKER
# =========================================================

def worker(params):

    Ef, Es = params

    print(f"START Ef={Ef:.2f}, Es={Es:.2f}", flush=True)

    start = time.time()

    rates = run_T_serial(T_values, Ef, Es)

    end =time.time()

    print(f"DONE  Ef={Ef:.2f}, Es={Es:.2f} | {(end-start)/60:.2f} mins", flush=True)

    temp_results = np.zeros((len(T_values), 2))

    for i in range(len(T_values)):
        temp_results[i,0] = T_values[i]
        temp_results[i,1] = rates[i]

    idx_max = np.argmax(temp_results[:,1])

    optimal_T = temp_results[idx_max, 0]
    max_rate = temp_results[idx_max, 1]

    return (Ef, Es, Ef/Es, optimal_T, max_rate, temp_results)



# =========================================================
# MAIN PARALLEL
# =========================================================

if __name__ == "__main__":

    Ef_values = np.logspace(np.log10(0.1), np.log10(20), 10)
    Es_values = np.logspace(np.log10(0.1), np.log10(20), 10)

    param_list = []


    T_values = np.arange(1, 500, 5)

    #Ef_values = [10, 100]      # check
    #Es_values = [0.1, 10]     # check

    #T_values = np.array([10, 50,100, 150, 200])       # check

    total_start = time.time()

    param_list = [(Ef, Es) for Ef in Ef_values for Es in Es_values]

    with mp.Pool(32) as pool:
        results = pool.map(worker, param_list)

    final_results = []
    all_data = []

    for Ef, Es, ratio, optimal_T, max_rate, temp_results in results:

        final_results.append([Ef, Es, ratio, optimal_T, max_rate])

        for row in temp_results:
            all_data.append([Ef, Es, ratio, row[0], row[1]])

    final_results = np.array(final_results)
    all_data = np.array(all_data)

    np.savetxt("full_Tleave_P.txt", all_data, header="Ef Es Ef_over_Es T_leave Rate")
    np.savetxt("optimal_Tleave_matrix_P.txt", final_results, header="Ef Es Ef_over_Es Optimal_Tleave Max_rate")

    total_end = time.time()

    print("\nTOTAL TIME (mins):", (total_end - total_start)/60)   




#===========================================================================================

'''

import numpy as np
import matplotlib.pyplot as plt

# ===== LOAD =====
data = np.loadtxt("optimal_Tleave_matrix_NB (copy).txt")

Ef = data[:,0]
Es = data[:,1]
Topt = data[:,3]

# ===== CLEAN =====
mask = (Es > 0) & np.isfinite(Topt)
Ef = Ef[mask]
Es = Es[mask]
Topt = Topt[mask]

# ===== DEFINE REGIONS =====
# you can tune thresholds
low_region  = Topt <= 5
high_region = Topt >= 300

region = np.zeros_like(Topt)

region[low_region]  = 0   # blue
region[high_region] = 1   # yellow
region[(~low_region) & (~high_region)] = 0.5  # intermediate

# ===== GRID =====
Ef_grid = np.logspace(np.log10(Ef.min()), np.log10(Ef.max()), 200)
Es_grid = np.logspace(np.log10(Es.min()), np.log10(Es.max()), 200)

Ef_mesh, Es_mesh = np.meshgrid(Ef_grid, Es_grid)

from scipy.interpolate import griddata

region_interp = griddata(
    (Ef, Es),
    region,
    (Ef_mesh, Es_mesh),
    method='nearest'
)

# ===== PLOT =====
plt.figure(figsize=(6,5))

# custom colormap
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["blue", "lightgray", "yellow"])

plt.pcolormesh(Ef_mesh, Es_mesh, region_interp,
               shading='auto', cmap=cmap)

# ===== DRAW BOUNDARY =====
# contour at transition
plt.contour(Ef_mesh, Es_mesh, region_interp,
            levels=[0.25, 0.75], colors='black', linewidths=1)

plt.xscale('log')
plt.yscale('log')

plt.xlabel("Ef")
plt.ylabel("Es")
plt.title("Strategy Regions (T* phases)")

plt.tight_layout()
plt.show()

'''
