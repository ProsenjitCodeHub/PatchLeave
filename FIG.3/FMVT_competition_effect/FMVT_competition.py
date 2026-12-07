import numpy as np
from numba import njit, prange

# ===============
# PARAMETERS
# ===============

N1 = 100
N = 15
tau = 100

regrowth_time = 500
steps = 100000
p = 0.01

L = N1 * N

Ef = 20
Es = 0.3

Et = 0.01

QTAB_FILE = "q_table.txt"
N_MAX = N * N
M_MAX = 20

EST_STEPS = 30000
EST_RUNS = 4
MAX_ITER = 8
TOL = 1e-3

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
                    food_timer, time_since_food,
                    regrowth_time, unused_threshold,
                    N, N1, tau,
                    food_eaten_agent,
                    patch_visits_agent,
                    energy_agent,
                    travelling, travel_left, origin_i, origin_j,
                    patch_time, travel_time,
                    patch_food, patch_cnt, qtab, E_star):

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
                    patch_cnt[(ax // N) * N1 + (ay // N)] += 1
                    time_since_food[ax, ay] = 0 
                    travelling[a] = 0 
                    
                    if food_sites[ax, ay] == 1 and food_present[ax, ay] == 1:
   
                        food_present[ax, ay] = 0
                        patch_food[(ax // N) * N1 + (ay // N)] -= 1
                        food_timer[ax, ay] = regrowth_time
                        food_eaten_agent[a] += 1
                        energy_agent[a] += Ef
                        
                    break


    new_forager = np.zeros_like(forager)
    new_time = np.zeros_like(time_since_food)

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
        
        # ===== MVT: leave when expected marginal gain rate <= habitat average E* =====
        pk = (x // N) * N1 + (y // N)
        n_f = patch_food[pk]
        m_f = patch_cnt[pk]
        if n_f > N_MAX:
            n_f = N_MAX
        if m_f > M_MAX:
            m_f = M_MAX
        if m_f < 1:
            m_f = 1
        if Ef * qtab[n_f, m_f] - Es <= E_star:
            
            patch_visits_agent[agent] += 1
            energy_agent[agent] -= Et *tau
            travelling[agent] = 1
            patch_cnt[pk] -= 1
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

            new_time_val = time_since_food[x, y] + 1

            energy_agent[agent] -= Es
            patch_time[agent] += 1

        # ================= move =================
        if new_forager[nx, ny] == 0 and forager[nx, ny] <= 0:

            new_forager[nx, ny] = agent
            new_time[nx, ny] = new_time_val

            # ===== IMMEDIATE CONSUMPTION =====
            if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:
                food_present[nx, ny] = 0
                patch_food[(nx // N) * N1 + (ny // N)] -= 1
                food_timer[nx, ny] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef
                new_time[nx, ny] = 0

        else:
            # stay if blocked
            new_forager[x, y] = agent
            new_time[x, y] = time_since_food[x, y]+1

            # consume if staying
            if food_sites[x, y] == 1 and food_present[x, y] == 1:
                food_present[x, y] = 0
                patch_food[(x // N) * N1 + (y // N)] -= 1
                food_timer[x, y] = regrowth_time
                food_eaten_agent[agent] += 1
                energy_agent[agent] += Ef
                new_time[x, y] = 0


    # ================= UPDATE STATE =================
    forager[:, :] = new_forager
    time_since_food[:, :] = new_time

    # ================= REGROWTH =================
    for x in range(L):
        for y in range(L):

            if food_timer[x, y] > 0:
                food_timer[x, y] -= 1

                if food_timer[x, y] == 0 and food_sites[x, y] == 1:
                    food_present[x, y] = 1
                    patch_food[(x // N) * N1 + (y // N)] += 1
                    
    for a in range(1, travelling.shape[0]):
        if travelling[a] == 1:
            travel_left[a] -= 1
            travel_time[a] += 1


# =========================================================
# PARALLEL REALIZATIONS
# =========================================================

@njit(parallel=True)
def run_parallel(F, dist, E_star, qtab, n_runs, nsteps):
    # F = foragers per patch, dist: 0 = binomial, 1 = Poisson, 2 = negative binomial

    results = np.zeros((n_runs, 2))

    for run in prange(n_runs):


        np.random.seed(run + 1234)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)
        forager = np.zeros((L, L), dtype=np.int32)
        food_timer = np.zeros((L, L), dtype=np.int32)
        time_since_food = np.zeros((L, L), dtype=np.int32)
        patch_food = np.zeros(N1 * N1, dtype=np.int64)
        patch_cnt = np.zeros(N1 * N1, dtype=np.int64)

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
            patch_food[k] = food_count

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
            patch_cnt[k] = F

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
        for t in range(nsteps):
            one_step_update(food_sites, food_present, forager,
                            food_timer, time_since_food,
                            regrowth_time, 0,
                            N, N1, tau,
                            food_eaten_agent,
                            patch_visits_agent,
                            energy_agent, travelling, travel_left, origin_i, origin_j, patch_time, travel_time,
                            patch_food, patch_cnt, qtab, E_star)
                            

        intake = food_eaten_agent / nsteps          # food items per forager per time step
        rates = (food_eaten_agent * Ef - Es * patch_time - Et * travel_time) / nsteps
        results[run, 0] = np.mean(intake[1:])       # agent ids start at 1
        results[run, 1] = np.mean(rates[1:])

    return results


# =========================================================
# MAIN LOOP
# =========================================================

if __name__ == "__main__":

    qtab = np.loadtxt(QTAB_FILE)
    assert qtab.shape[0] > N_MAX and qtab.shape[1] > M_MAX, "q_table.txt too small"

    F_values = np.arange(1, 20, 2)
    dist_names = ["Binomial", "Poisson", "NegBinomial"]

    out = [F_values]
    estars = [F_values]
    header = "Foragers_per_patch"
    for dist in range(3):
        means, stds, es_list = [], [], []
        for F in F_values:

            E_star = 0.0
            for it in range(MAX_ITER):
                r = run_parallel(F, dist, E_star, qtab, EST_RUNS, EST_STEPS)
                E_new = np.mean(r[:, 1])
                print(f"  {dist_names[dist]} F={F} iter {it}: E*={E_star:.5f} -> {E_new:.5f}", flush=True)
                if abs(E_new - E_star) < TOL:
                    E_star = E_new
                    break
                E_star = E_new
            # --- final long run with the converged E* ---
            r = run_parallel(F, dist, E_star, qtab, n_realizations, steps)
            means.append(np.mean(r[:, 0]))
            stds.append(np.std(r[:, 0]))
            es_list.append(E_star)
            print(f"{dist_names[dist]}: F = {F}, E* = {E_star:.5f}, intake = {means[-1]:.5f} +- {stds[-1]:.5f}", flush=True)
        out += [np.array(means), np.array(stds)]
        estars.append(np.array(es_list))
        header += f"  Mean_{dist_names[dist]}  Std_{dist_names[dist]}"

    np.savetxt("intake_vs_F_MVT.txt", np.column_stack(out), header=header)
    np.savetxt("Estar_vs_F_MVT.txt", np.column_stack(estars),
               header="Foragers_per_patch  Estar_Binomial  Estar_Poisson  Estar_NegBinomial")
