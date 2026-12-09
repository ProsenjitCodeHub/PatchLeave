import numpy as np
from numba import njit
import multiprocessing as mp
import time

# ===================
# PARAMETERS
# ===================

N1 = 100
N = 15
tau = 100
foragers_per_patch = 3
regrowth_time = 500
steps = 100000
p = 0.01
Et = 0.01
n_realizations = 10

DIST = "NB"          # food distribution: "B", "P" or "NB"
DIST_CODE = {"B": 0, "P": 1, "NB": 2}[DIST]

L = N1 * N
NP = N1 * N1
NFP = foragers_per_patch
A = NP * NFP

MODES = [("FT", 1)]

T_COARSE = np.array([0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70,
                     100, 150, 200, 300, 500, 700, 1000, 1500, 2000])
N_COARSE = 5
N_FINE_POINTS = 11

# ===================
# PATCH POSITIONS
# ===================

patch_positions = np.array([(i*N, j*N) for i in range(N1)
                            for j in range(N1)], dtype=np.int32)


# ===========================
# NEIGHBOURS WITHIN PATCH
# ===========================

@njit(cache=True)
def patch_neighbours(x, y):
    x, y = np.int64(x), np.int64(y)
    x0, y0 = (x // N) * N, (y // N) * N
    return ((x0 + (x - x0 + 1) % N, y),
            (x0 + (x - x0 - 1) % N, y),
            (x, y0 + (y - y0 + 1) % N),
            (x, y0 + (y - y0 - 1) % N))


# ===========================
# NEIGHBOURING PATCHES
# ===========================

@njit(cache=True)
def neighbour_patches(i, j):
    return ((((i + 1) % N1) * N, j * N),
            (((i - 1) % N1) * N, j * N),
            (i * N, ((j + 1) % N1) * N),
            (i * N, ((j - 1) % N1) * N))
            


@njit(cache=True)
def choose_group_destination(forager, i, j, gsize, destination, free):
    neighbours = neighbour_patches(i, j)
    start = np.random.randint(4)

    for s in range(4):
        px, py = neighbours[(start + s) % 4]


        got = 0
        for _ in range(50 * gsize):
            x = np.random.randint(px, px + N)
            y = np.random.randint(py, py + N)

            if forager[x, y] != 0:
                continue

            duplicate = False
            for m in range(got):
                if destination[m, 0] == x and destination[m, 1] == y:
                    duplicate = True
                    break

            if not duplicate:
                destination[got, 0] = x
                destination[got, 1] = y
                got += 1
                if got == gsize:
                    return True

        count = 0
        for x in range(px, px + N):
            for y in range(py, py + N):
                if forager[x, y] == 0:
                    free[count, 0] = x
                    free[count, 1] = y
                    count += 1

        if count >= gsize:
            for m in range(gsize):
                r = m + np.random.randint(count - m)
                x, y = free[m, 0], free[m, 1]
                free[m, 0], free[m, 1] = free[r, 0], free[r, 1]
                free[r, 0], free[r, 1] = x, y
                destination[m, 0] = free[m, 0]
                destination[m, 1] = free[m, 1]
            return True

    return False


# ===========================
# FOOD CAPTURE AND REGROWTH
# ===========================

@njit(cache=True)
def capture_food(food_present, food_eaten, a, x, y, t, queue, tail):
    food_present[x, y] = 0
    food_eaten[a] += 1
    queue[tail, 0] = x
    queue[tail, 1] = y
    queue[tail, 2] = t + regrowth_time
    return (tail + 1) % len(queue)


# =========================================================
# ONE STEP UPDATE
# =========================================================

@njit(cache=True)
def one_step_update(t, T_leave, gsize, food_present, forager,
                    positions, time_in_patch, decided,
                    travelling, travel_left, origin,
                    food_eaten, visits, patch_time, travel_time,
                    queue, head, tail, proposed, group_leave,
                    searching, destination, free):

    G = len(travelling)

    # ================= REGROWTH =================

    while head != tail and queue[head, 2] <= t:
        x, y = queue[head, 0], queue[head, 1]
        food_present[x, y] = 1
        head = (head + 1) % len(queue)

    # ================= ARRIVAL =================
    
    for g in range(G):
        if not travelling[g] or travel_left[g] > 0:
            continue

        i, j = origin[g, 0], origin[g, 1]
        if not choose_group_destination(forager, i, j, gsize, destination, free):
            continue

        travelling[g] = 0
        for m in range(gsize):
            a = g * gsize + 1 + m
            x, y = destination[m, 0], destination[m, 1]
            forager[x, y] = a
            positions[a, 0], positions[a, 1] = x, y
            time_in_patch[a] = 0
            decided[a] = 0
            if food_present[x, y]:
                tail = capture_food(food_present, food_eaten, a, x, y, t, queue, tail)

    # ================= LEAVE OR STAY =================
    
    n_search = 0
    for g in range(G):
        group_leave[g] = 0
        if travelling[g]:
            continue

        first = g * gsize + 1
        votes = 0
        for a in range(first, first + gsize):
            if time_in_patch[a] >= T_leave:
                decided[a] = 1
            votes += decided[a]


        if 2 * votes >= gsize:
            group_leave[g] = 1
            continue

        # ================= MOVEMENTS =================
        
        for a in range(first, first + gsize):
            x, y = positions[a, 0], positions[a, 1]
            proposed[a, 0], proposed[a, 1] = x, y
            searching[n_search] = a
            n_search += 1

            neighbours = patch_neighbours(x, y)
            count = 0
            for nx, ny in neighbours:
                if forager[nx, ny] == 0:
                    count += 1

            if count > 0:
                r = np.random.randint(count)
                for nx, ny in neighbours:
                    if forager[nx, ny] == 0:
                        if r == 0:
                            proposed[a, 0], proposed[a, 1] = nx, ny
                            break
                        r -= 1

    # ================= RESOLVE MOVEMENT CONFLICTS =================

    for k in range(n_search - 1, 0, -1):
        r = np.random.randint(k + 1)
        searching[k], searching[r] = searching[r], searching[k]

    for k in range(n_search):
        a = searching[k]
        x, y = positions[a, 0], positions[a, 1]
        nx, ny = proposed[a, 0], proposed[a, 1]

        if nx == x and ny == y:
            continue
        if forager[nx, ny] == 0:
            forager[nx, ny] = a
        else:
            proposed[a, 0], proposed[a, 1] = x, y

    # ================= DEPARTURE =================
    
    for g in range(G):
        if not group_leave[g]:
            continue

        first = g * gsize + 1
        origin[g, 0] = positions[first, 0] // N
        origin[g, 1] = positions[first, 1] // N

        for a in range(first, first + gsize):
            x, y = positions[a, 0], positions[a, 1]
            forager[x, y] = 0
            visits[a] += 1

        travelling[g] = 1
        travel_left[g] = tau

    # ================= MOVE AND CONSUME =================
    
    for k in range(n_search):
        a = searching[k]
        x, y = positions[a, 0], positions[a, 1]
        nx, ny = proposed[a, 0], proposed[a, 1]

        if nx != x or ny != y:
            forager[x, y] = 0

        forager[nx, ny] = a
        positions[a, 0], positions[a, 1] = nx, ny
        time_in_patch[a] += 1
        patch_time[a] += 1

        if food_present[nx, ny]:
            tail = capture_food(food_present, food_eaten, a, nx, ny, t, queue, tail)

    # ================= TRAVEL =================
    
    for g in range(G):
        if travelling[g]:
            travel_left[g] -= 1
            first = g * gsize + 1
            for a in range(first, first + gsize):
                travel_time[a] += 1

    return head, tail


# =========================================================
# ONE REALIZATION
# =========================================================

@njit(cache=True)
def simulate_one(T_leave, gsize, Ef, Es, dist, seed):
    np.random.seed(seed)
    G = A // gsize

    food_present = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)
    positions = np.zeros((A + 1, 2), dtype=np.int32)
    time_in_patch = np.zeros(A + 1, dtype=np.int64)
    decided = np.zeros(A + 1, dtype=np.int8)

    # Initialize food
    
    mu = N * N * p
    disp = 1
    n_food = 0
    for x0, y0 in patch_positions:
        if dist == 0:
            F = np.random.binomial(N*N, p)
        elif dist == 1:
            F = np.random.poisson(mu)
        else:
            F = np.random.negative_binomial(disp, disp / (disp + mu))
        F = min(F, N*N)
        if F > 0:
            chosen = np.random.choice(N*N, F, replace=False)
            for c in chosen:
                food_present[x0 + c // N, y0 + c % N] = 1
            n_food += F

    # Initialize agents
    
    a = 1
    for x0, y0 in patch_positions:
        chosen = np.random.choice(N*N, NFP, replace=False)
        for c in chosen:
            x, y = x0 + c // N, y0 + c % N
            forager[x, y] = a
            positions[a, 0], positions[a, 1] = x, y
            a += 1

    # Agent statistics
    
    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    patch_time = np.zeros(A + 1)
    travel_time = np.zeros(A + 1)

    
    travelling = np.zeros(G, dtype=np.int8)
    travel_left = np.zeros(G, dtype=np.int64)
    origin = np.zeros((G, 2), dtype=np.int32)

  
    queue = np.empty((n_food + 1, 3), dtype=np.int64)
    head = tail = 0
    proposed = np.empty_like(positions)
    group_leave = np.zeros(G, dtype=np.int8)
    searching = np.empty(A, dtype=np.int64)
    destination = np.empty((NFP, 2), dtype=np.int32)
    free = np.empty((N*N, 2), dtype=np.int32)
    
    for t in range(steps):
        head, tail = one_step_update(
            t, T_leave, gsize, food_present, forager,
            positions, time_in_patch, decided,
            travelling, travel_left, origin,
            food_eaten, visits, patch_time, travel_time,
            queue, head, tail, proposed, group_leave,
            searching, destination, free)

    rates = (food_eaten[1:] * Ef - Es * patch_time[1:] - Et * travel_time[1:]) / steps

    return (np.mean(rates), np.sum(food_eaten[1:]), np.sum(visits[1:]),
            np.sum(patch_time[1:]), np.sum(travel_time[1:]))


# =========================================================
# REALIZATIONS FOR ONE THRESHOLD
# =========================================================

@njit(cache=True)
def run_realizations(T_leave, gsize, Ef, Es, dist, n_runs):
    rates = np.zeros(n_runs)
    food = vis = ptime = ttime = 0.0

    for run in range(n_runs):
        r, f, v, pt, tt = simulate_one(T_leave, gsize, Ef, Es, dist, run + 1234)
        rates[run] = r
        food += f
        vis += v
        ptime += pt
        ttime += tt

    mean_rate = np.mean(rates)
    var = 0.0
    for run in range(n_runs):
        var += (rates[run] - mean_rate) ** 2
    std_rate = np.sqrt(var / (n_runs - 1))

    return mean_rate, std_rate, food, vis, ptime, ttime


# =========================================================
# OPTIMAL THRESHOLD AND DATA COLLECTION
# =========================================================

def run_thresholds(T_values, gsize, Ef, Es, label, n_runs):
    results = np.zeros((len(T_values), 6))
    for i, T in enumerate(T_values):
        start = time.time()
        results[i] = run_realizations(T, gsize, Ef, Es, DIST_CODE, n_runs)
        print(f"{label}: Ef={Ef:.2f}, Es={Es:.2f}, T={T} "
              f"({i+1}/{len(T_values)}), rate={results[i,0]:.4f}, "
              f"{time.time()-start:.1f} s", flush=True)
    return results


def find_optimal_T(Ef, Es, gsize, label):

    coarse = run_thresholds(T_COARSE, gsize, Ef, Es, label + " coarse", N_COARSE)
    k = int(np.argmax(coarse[:, 0]))
    if k == len(T_COARSE) - 1:
        print(f"WARNING [{label}]: optimum at upper edge for Ef={Ef:.2f}, Es={Es:.2f}",
              flush=True)

    lo = T_COARSE[max(0, k-1)]
    hi = T_COARSE[min(k+1, len(T_COARSE)-1)]
    T_fine = np.unique(np.round(np.linspace(lo, hi, N_FINE_POINTS)).astype(np.int64))
    fine = run_thresholds(T_fine, gsize, Ef, Es, label + " fine", n_realizations)
    k = int(np.argmax(fine[:, 0]))

    rows = [(T, res, N_COARSE) for T, res in zip(T_COARSE, coarse)]
    rows += [(T, res, n_realizations) for T, res in zip(T_fine, fine)]
    rows.sort(key=lambda row: (row[0], row[2]))
    return T_fine[k], fine[k], rows


def make_row(Ef, Es, gsize, T, res, n_runs):
    rate, rate_std, food_tot, visits_tot, ptime_tot, ttime_tot = res
    n_tot = A * n_runs
    food_pf = food_tot / n_tot
    visits_pf = visits_tot / n_tot
    travel_frac = ttime_tot / (n_tot * steps)
    capture_rate = food_tot / ptime_tot if ptime_tot > 0 else 0.0

    if visits_tot > 0:
        food_pv = food_tot / visits_tot
        stay_pv = ptime_tot / visits_tot
    else:
        food_pv = food_pf
        stay_pv = ptime_tot / n_tot

    return [Ef, Es, Ef / Es, gsize, T, rate, rate_std,
            food_pf, visits_pf, capture_rate, food_pv, stay_pv,
            Ef * food_pv, Es * stay_pv, Et * tau, travel_frac, n_runs]


def worker(params):
    Ef, Es, label, gsize = params
    T_opt, best_res, rows = find_optimal_T(Ef, Es, gsize, label)
    best_row = make_row(Ef, Es, gsize, T_opt, best_res, n_realizations)
    all_rows = [make_row(Ef, Es, gsize, T, res, n) for T, res, n in rows]
    return label, best_row, all_rows


# =========================================================
# MAIN LOOP
# =========================================================

if __name__ == "__main__":

    Ef_values = np.logspace(np.log10(0.1), np.log10(20), 50)
    Es_values = np.logspace(np.log10(0.1), np.log10(1), 50)

    params = [(Ef, Es, label, gsize) for Ef in Ef_values for Es in Es_values
              for label, gsize in MODES]

    header = ("Ef Es Ef_over_Es group_size T_opt Mean_rate Rate_std "
              "Food_per_forager Visits_per_forager Capture_rate_per_search_step "
              "Food_per_visit Stay_per_visit Gain_per_visit "
              "Search_cost_per_visit Travel_cost_per_visit Travel_fraction n_realizations "
              "(group_size 1 = FT, group_size %d = CFT)" % NFP)

    best = {label: [] for label, gsize in MODES}
    all_data = []

    def save_results(suffix=""):
        for label, gsize in MODES:
            np.savetxt(f"optimal_{label}_matrix_{DIST}{suffix}.txt",
                       np.array(best[label]), header=header)
        np.savetxt(f"full_FT_{DIST}{suffix}.txt", np.array(all_data), header=header)

    start = time.time()
    with mp.Pool(32) as pool:
        for k, (label, best_row, all_rows) in enumerate(pool.imap_unordered(worker, params), 1):
            best[label].append(best_row)
            all_data.extend(all_rows)
            elapsed = time.time() - start
            eta = elapsed / k * (len(params) - k)
            print(f"{k}/{len(params)} done, {label} T_opt={best_row[4]} "
                  f"elapsed {elapsed/3600:.2f} h, ETA {eta/3600:.2f} h", flush=True)
            if k % 50 == 0:
                save_results("_partial")

    save_results()
    print("Done.")
