
#======================  data gain rate vs T_leave =========================================


import numpy as np
from numba import njit, prange
import multiprocessing as mp

# ===============
# PARAMETERS
# ===============

N1 = 100
N = 15
tau = 100
foragers_per_patch = 3

regrowth_time = 500
steps = 100000
p = 0.01

L = N1 * N + (N1 - 1) * tau


Et = 0.01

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

            F = np.random.binomial(N*N,p)

            #lam = N * N * p # same mean
            #F = np.random.poisson(lam)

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
                for idx in chosen_idx:
                    x, y = coords[idx]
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
# NEW PARALLEL FUNCTION
# =========================================================

def worker(params):

    Ef, Es, T_values = params

    print(f"START Ef={Ef:.2f}, Es={Es:.2f}", flush=True)

    rates = run_T_serial(T_values, Ef, Es)

    temp_results = np.zeros((len(T_values), 2))

    for i in range(len(T_values)):
        temp_results[i,0] = T_values[i]
        temp_results[i,1] = rates[i]

    idx_max = np.argmax(temp_results[:,1])

    optimal_T = temp_results[idx_max, 0]
    max_rate = temp_results[idx_max, 1]

    print(f"DONE Ef={Ef:.2f}, Es={Es:.2f}", flush=True)

    return (Ef, Es, Ef/Es, optimal_T, max_rate, temp_results)    

# =========================================================
# MAIN LOOP
# =========================================================

if __name__ == "__main__":

    Ef_values = np.logspace(np.log10(0.1), np.log10(20), 10)
    Es_values = np.logspace(np.log10(0.1), np.log10(20), 10)

    T_values = np.arange(1, 500, 5)

    param_list = [(Ef, Es, T_values) for Ef in Ef_values for Es in Es_values]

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

    np.savetxt("full_TGUT_B.txt", all_data,
               header="Ef Es Ef_over_Es T_GUT Mean_rate")

    np.savetxt("optimal_TGUT_matrix_B.txt", final_results,
               header="Ef Es Ef_over_Es Optimal_TGUT Max_rate")

    print("Done.")
