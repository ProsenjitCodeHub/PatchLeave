import numpy as np
from numba import njit, prange

# ===============
# PARAMETERS
# ===============

N1 = 100
N = 15
tau = 100
m_fix = 12                      # fixed number of captures before leaving for all foragers

regrowth_time = 500
steps = 100000
p = 0.01

L = N1 * N

Ef = 20
Es = 0.3

Et = 0.01

n_realizations = 10

# ===================
# PATCH POSITIONS
# ===================

patch_positions = np.zeros((N1*N1, 2), dtype=np.int32)
idx = 0
for i in range(N1):
    for j in range(N1):
        patch_positions[idx,0] = i * N
        patch_positions[idx,1] = j * N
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
    ps = N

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
                    food_timer, captures_in_patch,
                    regrowth_time, m_fix,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent,
                    travelling, travel_left, origin_i, origin_j,
                    patch_time, travel_time):

    L = forager.shape[0]
    patch_size = N
    

    for a in range(1, travelling.shape[0]):
    
        if travelling[a] == 1 and travel_left[a] <= 0:
            patch_neigh = neighbour_patches(origin_i[a], origin_j[a], N1, N, tau)
            r = np.random.randint(4)
            px = patch_neigh[r, 0]
            py = patch_neigh[r, 1]
            
            for _ in range(50):
                ax = np.random.randint(px, px + N)
                ay = np.random.randint(py, py + N)
                
                if forager[ax, ay] == 0:
                    forager[ax, ay] = a  
                    captures_in_patch[ax, ay] = 0 
                    travelling[a] = 0 
                    
                    if food_sites[ax, ay] == 1 and food_present[ax, ay] == 1:
   
                        food_present[ax, ay] = 0
                        food_timer[ax, ay] = regrowth_time
                        food_eaten_agent[a] += 1
                        energy_agent[a] += Ef
                        captures_in_patch[ax, ay] = 1
                        
                    break


    new_forager = np.zeros_like(forager)
    new_time = np.zeros_like(captures_in_patch)

    # count agents
    total_agents = 0
    for x in range(L):
        for y in range(L):
            if forager[x, y] > 0:
                total_agents += 1

    # ================= RANDOM SEQUENTIAL UPDATE =================

    positions = np.empty((total_agents, 2), dtype=np.int32)

    idx = 0
    for x in range(L):
        for y in range(L):
            if forager[x, y] > 0:
                positions[idx, 0] = x
                positions[idx, 1] = y
                idx += 1

    np.random.shuffle(positions)

    for (x, y) in positions:

        agent = forager[x, y]
        forager[x, y] = -1


        x0 = (x // patch_size) * patch_size
        y0 = (y // patch_size) * patch_size

        i = x0 // patch_size
        j = y0 // patch_size

        nx, ny = x, y


        # ================= LEAVE =================
        
        if captures_in_patch[x, y] >= m_fix:
            
            patch_visits_agent[agent] += 1
            energy_agent[agent] -= Et *tau
            travelling[agent] = 1
            travel_left[agent] = tau
            origin_i[agent] = i
            origin_j[agent] = j
            
            continue


        # ================= STAY =================
        else:

            neigh, count = patch_neighbours(x, y, x0, y0, N)

            if count > 0:
                moved = False
                for _ in range(count):
                    r = np.random.randint(count)
                    tx, ty = neigh[r]

                    if new_forager[tx, ty] == 0 and forager[tx, ty] <= 0:
                        nx, ny = tx, ty
                        moved = True
                        break

                if not moved:
                    nx, ny = x, y

            new_time_val = captures_in_patch[x, y]

            energy_agent[agent] -= Es
            patch_time[agent] += 1

        # ================= move =================
        if new_forager[nx, ny] == 0 and forager[nx, ny] <= 0:

            new_forager[nx, ny] = agent
            new_time[nx, ny] = new_time_val

            # ===== IMMEDIATE CONSUMPTION =====
            if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:
                food_present[nx, ny] = 0
                food_timer[nx, ny] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef
                new_time[nx, ny] += 1

        else:
            # stay if blocked
            new_forager[x, y] = agent
            new_time[x, y] = captures_in_patch[x, y]      # no +1

            # consume if staying
            if food_sites[x, y] == 1 and food_present[x, y] == 1:
                food_present[x, y] = 0
                food_timer[x, y] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef
                new_time[x, y] += 1


    # ================= UPDATE STATE =================
    forager[:, :] = new_forager
    captures_in_patch[:, :] = new_time

    # ================= REGROWTH =================
    for x in range(L):
        for y in range(L):

            if food_timer[x, y] > 0:
                food_timer[x, y] -= 1

                if food_timer[x, y] == 0 and food_sites[x, y] == 1:
                    food_present[x, y] = 1
                    
    for a in range(1, travelling.shape[0]):
        if travelling[a] == 1:
            travel_left[a] -= 1
            travel_time[a] += 1


# =========================================================
# PARALLEL REALIZATIONS

%\keywords{Suggested keywords}
# =========================================================

@njit(parallel=True)
def run_parallel(F, dist):
    # F = foragers per patch, dist: 0 = binomial, 1 = Poisson, 2 = negative binomial

    results = np.zeros(n_realizations)

    for run in prange(n_realizations):


        np.random.seed(run + 1234)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        captures_in_patch = np.zeros((L, L), dtype=np.int32)

        # initialize food
        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k,0]
            y0 = patch_positions[k,1]

            mu = N * N * p                                   # same mean for all three
            if dist == 0:
                food_count = np.random.binomial(N*N, p)      # binomial
            elif dist == 1:
                food_count = np.random.poisson(mu)           # Poisson
            else:
                disp = 1
                food_count = np.random.negative_binomial(disp, disp / (disp + mu))   # negative binomial
            food_count = min(food_count, N*N)

            coords = [(x, y) for x in range(x0, x0+N)
                             for y in range(y0, y0+N)]

            if food_count > 0:
                chosen_idx = np.random.choice(len(coords), food_count, replace=False)
                for idx in chosen_idx:
                    x, y = coords[idx]
                    food_sites[x,y] = 1
                    food_present[x,y] = 1                 

        # initialize agents
        agent_id = 1
        for k in range(patch_positions.shape[0]):
            x0 = patch_positions[k,0]
            y0 = patch_positions[k,1]
            
            chosen = np.random.choice(N*N, F, replace=False)

            for c in chosen:
                forager[x0+c // N, y0+c % N] = agent_id
                agent_id += 1

        num_agents = agent_id

        food_eaten_agent = np.zeros(num_agents)
        patch_visits_agent = np.zeros(num_agents)
        energy_agent = np.zeros(num_agents)
        
        travelling = np.zeros(num_agents, dtype=np.int32)
        travel_left = np.zeros(num_agents, dtype=np.int32)
        origin_i = np.zeros(num_agents, dtype=np.int32)
        origin_j = np.zeros(num_agents, dtype=np.int32)
        patch_time = np.zeros(num_agents)
        travel_time = np.zeros(num_agents)
        

        # simulate
        for t in range(steps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, captures_in_patch,
                            regrowth_time, m_fix,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent, travelling, travel_left, origin_i, origin_j, patch_time, travel_time)
                            

        intake = food_eaten_agent / steps
        results[run] = np.mean(intake[1:])

    return results


# =========================================================
# MAIN LOOP: intake per forager vs forager density, 3 food distributions
# =========================================================

F_values = np.arange(1, 20, 2)
dist_names = ["Binomial", "Poisson", "NegBinomial"]

out = [F_values]
header = "Foragers_per_patch"
for dist in range(3):
    means = []
    stds = []
    for F in F_values:
        res = run_parallel(F, dist)
        means.append(np.mean(res))
        stds.append(np.std(res))
        print(f"{dist_names[dist]}: F = {F}, intake = {means[-1]:.5f} +- {stds[-1]:.5f}", flush=True)
    out += [np.array(means), np.array(stds)]
    header += f"  Mean_{dist_names[dist]}  Std_{dist_names[dist]}"

np.savetxt("intake_vs_F_FN.txt", np.column_stack(out), header=header)
