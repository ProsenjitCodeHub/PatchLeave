import numpy as np
from numba import njit, prange

# ================= PARAMETERS =================

N1 = 100
N = 15
tau = 100
foragers_per_patch = 3

regrowth_time = 500
steps = 100000
p = 0.01

Et = 0.01
n_realizations = 10

L = N1 * N + (N1 - 1) * tau

# ================= PATCH POSITIONS =================

patch_positions = np.zeros((N1*N1, 2), dtype=np.int32)

idx = 0
for i in range(N1):
    for j in range(N1):
        patch_positions[idx, 0] = i * (N + tau)
        patch_positions[idx, 1] = j * (N + tau)
        idx += 1

# ================= NEIGHBOURS =================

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


@njit
def neighbour_patches(i, j, N1, N, tau):
    neigh = np.zeros((4, 2), dtype=np.int32)
    ps = N + tau

    neigh[0, 0] = ((i + 1) % N1) * ps
    neigh[0, 1] = j * ps

    neigh[1, 0] = ((i - 1) % N1) * ps
    neigh[1, 1] = j * ps

    neigh[2, 0] = i * ps
    neigh[2, 1] = ((j + 1) % N1) * ps

    neigh[3, 0] = i * ps
    neigh[3, 1] = ((j - 1) % N1) * ps

    return neigh

# ================= SAFE SHUFFLE =================

@njit
def shuffle_positions(pos):
    for i in range(pos.shape[0]-1, 0, -1):
        j = np.random.randint(i+1)

        tmp0 = pos[i, 0]
        tmp1 = pos[i, 1]

        pos[i, 0] = pos[j, 0]
        pos[i, 1] = pos[j, 1]

        pos[j, 0] = tmp0
        pos[j, 1] = tmp1

# ================= UPDATE =================

@njit
def one_step_update(food_sites, food_present, forager,
                    food_timer, time_spent, time_since_last_capture,
                    regrowth_time,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent,
                    food_in_patch_agent,
                    new_forager, new_time,
                    Ef, Es):

    L = forager.shape[0]
    ps = N + tau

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

    shuffle_positions(positions)

    for k in range(positions.shape[0]):
        x = positions[k, 0]
        y = positions[k, 1]

        agent = forager[x, y]
        forager[x, y] = -1

        time_since_last_capture[agent] += 1

        x0 = (x // ps) * ps
        y0 = (y // ps) * ps
        i = x0 // ps
        j = y0 // ps

        nx, ny = x, y

        neigh, count = patch_neighbours(x, y, x0, y0, N)

        if count > 0:
            for _ in range(count):
                r = np.random.randint(count)
                tx = neigh[r, 0]
                ty = neigh[r, 1]
                if new_forager[tx, ty] == 0:
                    nx, ny = tx, ty
                    break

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
                food_in_patch_agent[agent] += 1

                dt = time_since_last_capture[agent]
                marginal_rate = 1.0 / (dt + 1e-8)
                avg_rate = food_in_patch_agent[agent] / (new_time_val + tau + 1e-8)

                time_since_last_capture[agent] = 0

                if marginal_rate <= avg_rate:

                    food_in_patch_agent[agent] = 0
                    patch_visits_agent[agent] += 1
                    energy_agent[agent] -= Et * tau

                    neigh2 = neighbour_patches(i, j, N1, N, tau)
                    r = np.random.randint(4)

                    px = neigh2[r, 0]
                    py = neigh2[r, 1]

                    nx = np.random.randint(px, px + N)
                    ny = np.random.randint(py, py + N)

                    new_forager[nx, ny] = agent
                    new_time[nx, ny] = 0

        else:
            new_forager[x, y] = agent
            new_time[x, y] = time_spent[x, y] + 1

    forager[:, :] = new_forager
    time_spent[:, :] = new_time

    for x in range(L):
        for y in range(L):
            if food_timer[x, y] > 0:
                food_timer[x, y] -= 1
                if food_timer[x, y] == 0 and food_sites[x, y] == 1:
                    food_present[x, y] = 1

# ================= RUN SINGLE =================

@njit
def run_single(Ef, Es):

    results = np.zeros(n_realizations)

    for run in range(n_realizations):

        np.random.seed(run + 1234)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        time_spent = np.zeros((L, L), dtype=np.int32)
        new_forager = np.zeros((L, L), dtype=np.int32)
        new_time = np.zeros((L, L), dtype=np.int32)

        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            F = np.random.binomial(N*N, p)
            
            #lam = N * N * p # same mean
            #F = np.random.poisson(lam)

            # mu = N * N * p
            # disp=1
            # p_nb = disp / (disp + mu)
            # F = np.random.negative_binomial(disp, p_nb)
            # F = min(F, N*N)

            for _ in range(F):
                x = x0 + np.random.randint(N)
                y = y0 + np.random.randint(N)
                food_sites[x, y] = 1
                food_present[x, y] = 1

        agent_id = 1
        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            for _ in range(foragers_per_patch):
                x = x0 + np.random.randint(N)
                y = y0 + np.random.randint(N)
                forager[x, y] = agent_id
                agent_id += 1

        num_agents = agent_id

        food_eaten_agent = np.zeros(num_agents)
        patch_visits_agent = np.zeros(num_agents)
        energy_agent = np.zeros(num_agents)
        food_in_patch_agent = np.zeros(num_agents)
        time_since_last_capture = np.zeros(num_agents)

        for t in range(steps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, time_spent, time_since_last_capture,
                            regrowth_time,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent,
                            food_in_patch_agent,
                            new_forager, new_time,
                            Ef, Es)

        rates = (food_eaten_agent * Ef - Es * steps - Et*tau * patch_visits_agent) / (steps + tau * patch_visits_agent)

        results[run] = np.mean(rates[1:])

    return np.mean(results), np.std(results)

# ================= PARALLEL =================

@njit(parallel=True)
def run_MVT_parallel(param_list):

    nP = param_list.shape[0]
    results = np.zeros((nP, 4))

    for i in prange(nP):

        Ef = param_list[i,0]
        Es = param_list[i,1]

        R_star, std_R = run_single(Ef, Es)

        results[i,0] = Ef
        results[i,1] = Es
        results[i,2] = R_star
        results[i,3] = std_R

    return results

# ================= MAIN =================

Ef_values = np.logspace(np.log10(10), np.log10(200), 8)
Es_values = np.logspace(np.log10(0.1), np.log10(10), 8)

param_list = np.array([(Ef, Es) for Ef in Ef_values for Es in Es_values])

print("Running MVT over full grid B...")

final_results = run_MVT_parallel(param_list)

np.savetxt("FMVT_matrix_B.txt", final_results,
           header="Ef Es R_star Std")

print("Done.")
