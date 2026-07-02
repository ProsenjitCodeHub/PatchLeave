
import numpy as np
from numba import njit

# ===============
# PARAMETERS
# ===============

N1 = 100 
N = 15
tau = 100

regrowth_time = 500
steps = 100000
p = 0.01

Ef = 20
Es = 1
Et = 0.01

F_N = 20

n_realizations = 10


L = N1 * N + (N1 - 1) * tau

# ===================
# PATCH POSITIONS
# ===================

patch_positions = []
for i in range(N1):
    for j in range(N1):
        x = i * (N + tau)
        y = j * (N + tau)
        patch_positions.append((x, y))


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
# UPDATE
# ====================

@njit
def one_step_update(food_sites, food_present, forager,
                    food_timer, food_in_patch,
                    regrowth_time, F_N,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent):

    L = forager.shape[0]
    patch_size = N + tau

    new_forager = np.zeros_like(forager)
    new_food = np.zeros_like(food_in_patch)

    # count agents
    total_agents = 0
    for x in range(L):
        for y in range(L):
            if forager[x, y] > 0:
                total_agents += 1

    # collect positions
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
        leave_flag = False

        # ===== LEAVE =====
        if food_in_patch[x, y] >= F_N:
            leave_flag = True

            patch_visits_agent[agent] += 1
            energy_agent[agent] -= Et * tau

            patch_neigh = neighbour_patches(i, j, N1, N, tau)
            r = np.random.randint(4)

            px = patch_neigh[r, 0]
            py = patch_neigh[r, 1]

            nx = np.random.randint(px, px + N)
            ny = np.random.randint(py, py + N)

        # ===== STAY =====
        else:
            neigh, count = patch_neighbours(x, y, x0, y0, N)

            moved = False
            for _ in range(count):
                r = np.random.randint(count)
                tx, ty = neigh[r]

                if new_forager[tx, ty] == 0:
                    nx, ny = tx, ty
                    moved = True
                    break

            if not moved:
                nx, ny = x, y

            energy_agent[agent] -= Es

        # ===== MOVE =====
        if new_forager[nx, ny] == 0:

            new_forager[nx, ny] = agent
            new_food[nx, ny] = 0 if leave_flag else food_in_patch[x, y]

            # consume
            if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:
                food_present[nx, ny] = 0
                food_timer[nx, ny] = regrowth_time

                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef

                new_food[nx, ny] += 1

        else:
            new_forager[x, y] = agent
            new_food[x, y] = food_in_patch[x, y]

            if food_sites[x, y] == 1 and food_present[x, y] == 1:
                food_present[x, y] = 0
                food_timer[x, y] = regrowth_time

                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef

                new_food[x, y] += 1

    forager[:, :] = new_forager
    food_in_patch[:, :] = new_food

    # ===== REGROWTH =====
    for x in range(L):
        for y in range(L):
            if food_timer[x, y] > 0:
                food_timer[x, y] -= 1
                if food_timer[x, y] == 0 and food_sites[x, y] == 1:
                    food_present[x, y] = 1


# ======================================
# FINAL RUN FOR DIFFERENT FORAGER NUMBER
# ======================================

results = []

F_values = np.arange(1, 20, 2)

for F in F_values:


    all_mean_rates = []

    for run in range(n_realizations):

        rng = np.random.default_rng(run)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        food_in_patch = np.zeros((L, L), dtype=np.int32)

        # FOOD INITIALIZATION
        for (x0, y0) in patch_positions:
            
            food_count = rng.binomial(N**2, p)  # FOR BINOMIAL FOOD COUNT DISTRIBUTION

            # lam = N * N * p # same mean
            # food_count = np.random.poisson(lam)  # FOR POISSON FOOD COUNT DISTRIBUTION

            # mu = N * N * p
            # disp=1
            # p_nb = disp / (disp + mu)
            # food_count = np.random.negative_binomial(disp, p_nb)  # FOR NEGATIVE BINOMIAL FOOD COUNT DISTRIBUTION           



            food_count = min(food_count, N*N)



            coords = [(x, y) for x in range(x0, x0+N) for y in range(y0, y0+N)]
            chosen = rng.choice(len(coords), size=food_count, replace=False)

            for idx in chosen:
                x, y = coords[idx]
                food_sites[x, y] = 1
                food_present[x, y] = 1

        # FORAGER INITIALIZATION

        agent_id = 1
        for (x0, y0) in patch_positions:
            coords = [(x, y) for x in range(x0, x0+N) for y in range(y0, y0+N)]
            nF = min(F, len(coords))

            chosen = rng.choice(len(coords), size=nF, replace=False)

            for idx in chosen:
                x, y = coords[idx]
                forager[x, y] = agent_id
                agent_id += 1

        num_agents = agent_id

        food_eaten_agent = np.zeros(num_agents, dtype=np.int32)
        patch_visits_agent = np.zeros(num_agents, dtype=np.int32)
        energy_agent = np.zeros(num_agents)

        # SIMULATION
        for t in range(steps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, food_in_patch,
                            regrowth_time, F_N,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent)

        # rates = (food_eaten_agent * Ef - Es * steps - Et * tau * patch_visits_agent) / (steps + tau * patch_visits_agent)
        rates = food_eaten_agent / steps

        mean_rate = np.mean(rates[1:])
        all_mean_rates.append(mean_rate)

    mean_all = np.mean(all_mean_rates)
    std_all = np.std(all_mean_rates)


    results.append([F, mean_all, std_all])


# SAVE
results = np.array(results)
np.savetxt("FN_intake_vs_F_B.txt", results,
           header="Foragers_per_patch   Mean_intake   Std_intake")



