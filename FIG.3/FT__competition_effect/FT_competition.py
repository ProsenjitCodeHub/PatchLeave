
import numpy as np
from numba import njit, prange

# ===============
# PARAMETERS
# ===============

N1 = 100
N = 15
tau = 100

T_leave = 200

regrowth_time = 500
steps = 100000
p = 0.01

L = N1 * N + (N1 - 1) * tau

Ef = 20
Es = 1

Et = 0.01


n_realizations = 10




# ===================
# PATCH POSITIONS
# ===================

patch_positions = np.zeros((N1 * N1, 2), dtype=np.int32)

idx = 0
for i in range(N1):
    for j in range(N1):
        patch_positions[idx, 0] = i * (N + tau)
        patch_positions[idx, 1] = j * (N + tau)
        idx += 1


# ===========================
# WITHIN PATCH NEIGHBOURS
# ===========================

@njit
def patch_neighbours(x, y, x0, y0, N):

    neigh = np.zeros((4, 2), dtype=np.int32)

    if not (x0 <= x < x0 + N and y0 <= y < y0 + N):
        return neigh, 0

    lx = x - x0
    ly = y - y0

    neigh[0, 0] = x0 + ((lx + 1) % N)
    neigh[0, 1] = y

    neigh[1, 0] = x0 + ((lx - 1) % N)
    neigh[1, 1] = y

    neigh[2, 0] = x
    neigh[2, 1] = y0 + ((ly + 1) % N)

    neigh[3, 0] = x
    neigh[3, 1] = y0 + ((ly - 1) % N)

    return neigh, 4

# ===========================
# PATCH NEIGHBOURS
# ===========================

@njit
def neighbour_patches(i, j, N1, N, tau):

    neigh = np.zeros((4, 2), dtype=np.int32)

    patch_size = N + tau

    neigh[0, 0] = ((i + 1) % N1) * patch_size
    neigh[0, 1] = j * patch_size

    neigh[1, 0] = ((i - 1) % N1) * patch_size
    neigh[1, 1] = j * patch_size

    neigh[2, 0] = i * patch_size
    neigh[2, 1] = ((j + 1) % N1) * patch_size

    neigh[3, 0] = i * patch_size
    neigh[3, 1] = ((j - 1) % N1) * patch_size

    return neigh


# ====================
# ONE STEP UPDATE
# ====================

@njit
def one_step_update(food_sites, food_present, forager,
                    food_timer, time_spent,
                    regrowth_time, T_leave,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent):

    L = forager.shape[0]
    patch_size = N + tau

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
                positions[idx, 0] = x
                positions[idx, 1] = y
                idx += 1

    np.random.shuffle(positions)

    for k in range(total_agents):

        x = positions[k, 0]
        y = positions[k, 1]

        agent = forager[x, y]
        forager[x, y] = -1

        x0 = (x // patch_size) * patch_size
        y0 = (y // patch_size) * patch_size

        i = x0 // patch_size
        j = y0 // patch_size

        nx, ny = x, y

        if time_spent[x, y] >= T_leave:

            patch_visits_agent[agent] += 1
            energy_agent[agent] -= Et * tau

            patch_neigh = neighbour_patches(i, j, N1, N, tau)

            r = np.random.randint(4)
            px = patch_neigh[r, 0]
            py = patch_neigh[r, 1]

            nx = np.random.randint(px, px + N)
            ny = np.random.randint(py, py + N)

            new_time_val = 0

        else:

            neigh, count = patch_neighbours(x, y, x0, y0, N)

            if count > 0:
                moved = False
                for _ in range(count):
                    r = np.random.randint(count)
                    tx = neigh[r, 0]
                    ty = neigh[r, 1]

                    if new_forager[tx, ty] == 0:
                        nx, ny = tx, ty
                        moved = True
                        break

                if not moved:
                    nx, ny = x, y

            new_time_val = time_spent[x, y] + 1
            energy_agent[agent] -= Es

        if new_forager[nx, ny] == 0:

            new_forager[nx, ny] = agent
            new_time[nx, ny] = new_time_val

            if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:
                food_present[nx, ny] = 0
                food_timer[nx, ny] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef

        else:
            new_forager[x, y] = agent
            new_time[x, y] = time_spent[x, y] + 1

            if food_sites[x, y] == 1 and food_present[x, y] == 1:
                food_present[x, y] = 0
                food_timer[x, y] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef

    forager[:, :] = new_forager
    time_spent[:, :] = new_time

    for x in range(L):
        for y in range(L):
            if food_timer[x, y] > 0:
                food_timer[x, y] -= 1
                if food_timer[x, y] == 0 and food_sites[x, y] == 1:
                    food_present[x, y] = 1

# ==========================================
# PARALLEL FUNCTION OVER RALIZATION
# ==========================================

@njit(parallel=True)
def simulate_all(n_realizations, foragers_per_patch):

    results = np.zeros(n_realizations)

    for run in prange(n_realizations):

        # reinitialize
        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        time_spent = np.zeros((L, L), dtype=np.int32)

        # ======================
        # FOOD INITIALIZATION
        # ======================

        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            food_count = np.random.binomial(N*N, p) # FOR BINOMIAL FOOD COUNT DISTRIBUTION

            # lam = N * N * p # same mean
            # food_count = np.random.poisson(lam)   # FOR POISSON FOOD COUNT DISTRIBUTION

            # mu = N * N * p
            # disp=1
            # p_nb = disp / (disp + mu)
            # food_count = np.random.negative_binomial(disp, p_nb)   # FOR NEGATIVE BINOMIAL FOOD COUNT DISTRIBUTION        



            F = min(food_count, N*N)



            placed = 0

            while placed < food_count:
                i = np.random.randint(N)
                j = np.random.randint(N)
                x = x0 + i
                y = y0 + j

                if food_sites[x, y] == 0:
                    food_sites[x, y] = 1
                    food_present[x, y] = 1
                    placed += 1


        # ======================
        # FORAGER INITIALIZATION
        # ======================

        agent_id = 0

        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            for f in range(foragers_per_patch):
                x = x0 + np.random.randint(N)
                y = y0 + np.random.randint(N)

                forager[x, y] = agent_id
                agent_id += 1

        num_agents = agent_id

        food_eaten_agent = np.zeros(num_agents)
        patch_visits_agent = np.zeros(num_agents)
        energy_agent = np.zeros(num_agents)

        # ======================
        # SIMULATION
        # ======================

        for t in range(steps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, time_spent,
                            regrowth_time, T_leave,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent)

        # ======================
        # RATE
        # ======================

        #rates = (food_eaten_agent * Ef - Es * steps - Et*tau * patch_visits_agent) / (steps + tau * patch_visits_agent)
        rates = food_eaten_agent / steps 
 
        results[run] = np.mean(rates)

    return results


# ========================================
# FINAL RUN FOR DIFFERENT FORAGER NUMBER
# ========================================

F_values = np.arange(1, 20, 2)

mean_list = []
std_list = []

for F in F_values:


    results = simulate_all(n_realizations, F)

    mean_intake = np.mean(results)
    std_intake  = np.std(results)

    mean_list.append(mean_intake)
    std_list.append(std_intake)


data = np.column_stack((F_values, mean_list, std_list))

np.savetxt("FT_pop_intake_B.txt", data,
           header="Foragers_per_patch   Mean_intake   Std_intake")


     