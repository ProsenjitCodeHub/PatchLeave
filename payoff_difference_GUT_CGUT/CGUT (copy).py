import sys
import time
import numpy as np
from numba import njit
import multiprocessing as mp

# =====================
# PARAMETERS
# =====================


N1 = 100   
N = 15
tau = 100


foragers_per_patch = 3
regrowth_time = 500
steps = 100000


p = 0.3
Et = 0.01
n_realizations = 10
n_cores = 32

# food distribution: 0 = binomial, 1 = Poisson, 2 = negative binomial

dist = 2
if len(sys.argv) > 1:
    if sys.argv[1] == "B":
        dist = 0
    elif sys.argv[1] == "P":
        dist = 1
    elif sys.argv[1] == "NB":
        dist = 2
tag = ["B", "P", "NB"][dist]

# coarse and fine search

T_coarse = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000]
n_coarse = 5
n_fine_points = 11

# environments

Ef_values = np.logspace(np.log10(0.1), np.log10(20), 50)
Es_values = np.logspace(np.log10(0.1), np.log10(1), 50)

L = N1 * N                          # lattice size
NP = N1 * N1                        # number of patches
A = NP * foragers_per_patch         # number of foragers

# top-left corner of every patch
patch_x = np.zeros(NP, dtype=np.int32)
patch_y = np.zeros(NP, dtype=np.int32)
k = 0
for i in range(N1):
    for j in range(N1):
        patch_x[k] = i * N
        patch_y[k] = j * N
        k += 1


# =====================================================
# Find free sites in a neighbouring patch (for arrival)
# =====================================================
@njit(cache=True)
def find_landing_sites(forager, i, j, size, out_x, out_y, free_x, free_y):
    # try the 4 neighbouring patches, starting from a random one;
    # return True and put `size` different free sites in out_x, out_y
    start = np.random.randint(4)
    for s in range(4):
        r = (start + s) % 4
        if r == 0:
            pi = (i + 1) % N1
            pj = j
        elif r == 1:
            pi = (i - 1) % N1
            pj = j
        elif r == 2:
            pi = i
            pj = (j + 1) % N1
        else:
            pi = i
            pj = (j - 1) % N1
        px = pi * N
        py = pj * N

        # first: a few random guesses (patches are usually almost empty)
        got = 0
        tries = 0
        while got < size and tries < 50 * size:
            tries += 1
            x = np.random.randint(px, px + N)
            y = np.random.randint(py, py + N)
            if forager[x, y] != 0:
                continue
            already = False
            for k in range(got):
                if out_x[k] == x and out_y[k] == y:
                    already = True
            if not already:
                out_x[got] = x
                out_y[got] = y
                got += 1
        if got == size:
            return True

        # otherwise: list all free sites of this patch and pick randomly from the list
        n_free = 0
        for x in range(px, px + N):
            for y in range(py, py + N):
                if forager[x, y] == 0:
                    free_x[n_free] = x
                    free_y[n_free] = y
                    n_free += 1
        if n_free >= size:
            for k in range(size):
                r2 = k + np.random.randint(n_free - k)        # random site not picked yet
                tmpx = free_x[k]
                tmpy = free_y[k]
                free_x[k] = free_x[r2]
                free_y[k] = free_y[r2]
                free_x[r2] = tmpx
                free_y[r2] = tmpy
                out_x[k] = free_x[k]
                out_y[k] = free_y[k]
            return True
    return False                                            # all 4 neighbours too full


# =====================================================
# One simulation of a population that all uses threshold T_leave
#   gsize = 1 : GUT,   gsize = 3 : CGUT
# returns: mean net rate, and the totals of food, visits, search time, travel time
# =====================================================
@njit(cache=True)
def simulate(T_leave, gsize, Ef, Es, seed):
    # the food distribution is the global `dist` set at the top

    np.random.seed(seed)
    G = A // gsize                                          # number of groups

    food_present = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)              # forager number on each site (0 = empty)
    claimed = np.zeros((L, L), dtype=np.int8)

    # ---------- food ----------
    mu = N * N * p
    disp = 1
    p_nb = disp / (disp + mu)
    n_food_total = 0
    for k in range(NP):
        if dist == 0:
            F = np.random.binomial(N * N, p)
        elif dist == 1:
            F = np.random.poisson(mu)
        else:
            F = np.random.negative_binomial(disp, p_nb)
        if F > N * N:
            F = N * N
        if F > 0:
            chosen = np.random.choice(N * N, F, replace=False)
            for c in chosen:
                food_present[patch_x[k] + c // N, patch_y[k] + c % N] = 1
            n_food_total += F

    # list of eaten items waiting to regrow (in the order they were eaten)
    size_q = n_food_total + 1
    regrow_x = np.empty(size_q, dtype=np.int32)
    regrow_y = np.empty(size_q, dtype=np.int32)
    regrow_t = np.empty(size_q, dtype=np.int64)
    first = 0
    last = 0
    n_waiting = 0

    # ---------- foragers: 3 per patch; forager a belongs to group (a-1)//gsize ----------
    ax = np.empty(A + 1, dtype=np.int32)
    ay = np.empty(A + 1, dtype=np.int32)
    clock = np.zeros(A + 1, dtype=np.int64)                 # GUT clock
    decided = np.zeros(A + 1, dtype=np.int8)                # 1 = wants to leave
    a = 1
    for k in range(NP):
        chosen = np.random.choice(N * N, foragers_per_patch, replace=False)
        for c in chosen:
            x = patch_x[k] + c // N
            y = patch_y[k] + c % N
            forager[x, y] = a
            ax[a] = x
            ay[a] = y
            a += 1

    # travel (all members of a group travel together)
    travelling = np.zeros(G, dtype=np.int8)
    travel_left = np.zeros(G, dtype=np.int64)
    from_i = np.zeros(G, dtype=np.int32)
    from_j = np.zeros(G, dtype=np.int32)
    group_leave = np.zeros(G, dtype=np.int8)

    # what we measure
    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    search_time = np.zeros(A + 1)
    travel_time = np.zeros(A + 1)

    # work arrays
    target_x = np.empty(A + 1, dtype=np.int32)
    target_y = np.empty(A + 1, dtype=np.int32)
    used_x = np.empty(A + 1, dtype=np.int32)
    used_y = np.empty(A + 1, dtype=np.int32)
    movers = np.empty(A, dtype=np.int64)
    free_x = np.empty(N * N, dtype=np.int32)
    free_y = np.empty(N * N, dtype=np.int32)
    out_x = np.empty(foragers_per_patch, dtype=np.int32)
    out_y = np.empty(foragers_per_patch, dtype=np.int32)
    nx = np.empty(4, dtype=np.int64)                        # the 4 neighbours of a site
    ny = np.empty(4, dtype=np.int64)

    for t in range(steps):

        # ---------- 1. food regrowth ----------
        while n_waiting > 0 and regrow_t[first] <= t:
            food_present[regrow_x[first], regrow_y[first]] = 1
            first = (first + 1) % size_q
            n_waiting -= 1

        # ---------- 2. arrivals: groups whose travel is over land in a neighbouring patch ----------
        for g in range(G):
            if travelling[g] == 1 and travel_left[g] <= 0:
                ok = find_landing_sites(forager, from_i[g], from_j[g], gsize,
                                        out_x, out_y, free_x, free_y)
                if ok:
                    travelling[g] = 0
                    for m in range(gsize):
                        a = g * gsize + 1 + m
                        x = out_x[m]
                        y = out_y[m]
                        forager[x, y] = a
                        ax[a] = x
                        ay[a] = y
                        clock[a] = 0
                        decided[a] = 0
                        if food_present[x, y] == 1:          # lands on food
                            food_present[x, y] = 0
                            food_eaten[a] += 1
                            regrow_x[last] = x
                            regrow_y[last] = y
                            regrow_t[last] = t + regrowth_time
                            last = (last + 1) % size_q
                            n_waiting += 1
                # if not ok: all neighbours full, keep travelling one more step

        # ---------- 3. leaving decisions and where each searcher wants to step ----------
        for g in range(G):
            if travelling[g] == 1:
                group_leave[g] = 0
                continue
            n_decided = 0
            for m in range(gsize):
                a = g * gsize + 1 + m
                if clock[a] >= T_leave:
                    decided[a] = 1                          # a decision to leave is kept
                n_decided += decided[a]
            if 2 * n_decided >= gsize:                      # at least half want to leave
                group_leave[g] = 1
            else:
                group_leave[g] = 0

            for m in range(gsize):
                a = g * gsize + 1 + m
                x = ax[a]
                y = ay[a]
                target_x[a] = x
                target_y[a] = y
                if group_leave[g] == 1:
                    continue
                # the 4 neighbouring sites inside the patch (periodic inside the patch)
                x0 = (x // N) * N
                y0 = (y // N) * N
                nx[0] = x0 + (x - x0 + 1) % N; ny[0] = y
                nx[1] = x0 + (x - x0 - 1) % N; ny[1] = y
                nx[2] = x;                     ny[2] = y0 + (y - y0 + 1) % N
                nx[3] = x;                     ny[3] = y0 + (y - y0 - 1) % N
                n_empty = 0
                for d in range(4):
                    if forager[nx[d], ny[d]] == 0:
                        n_empty += 1
                if n_empty > 0:
                    r = np.random.randint(n_empty)          # pick one of the empty neighbours
                    for d in range(4):
                        if forager[nx[d], ny[d]] == 0:
                            if r == 0:
                                target_x[a] = nx[d]
                                target_y[a] = ny[d]
                                break
                            r -= 1

        # ---------- 4. two searchers want the same site: the first in random order gets it ----------
        n_movers = 0
        for g in range(G):
            if travelling[g] == 0 and group_leave[g] == 0:
                for m in range(gsize):
                    movers[n_movers] = g * gsize + 1 + m
                    n_movers += 1
        for k in range(n_movers - 1, 0, -1):                # shuffle the movers
            r = np.random.randint(k + 1)
            tmp = movers[k]
            movers[k] = movers[r]
            movers[r] = tmp

        n_used = 0
        for k in range(n_movers):
            a = movers[k]
            if target_x[a] == ax[a] and target_y[a] == ay[a]:
                continue
            if claimed[target_x[a], target_y[a]] == 0:
                claimed[target_x[a], target_y[a]] = 1
                used_x[n_used] = target_x[a]
                used_y[n_used] = target_y[a]
                n_used += 1
            else:                                           # lost the site: stay
                target_x[a] = ax[a]
                target_y[a] = ay[a]
        for k in range(n_used):
            claimed[used_x[k], used_y[k]] = 0

        # ---------- 5. leaving groups go off the grid ----------
        for g in range(G):
            if travelling[g] == 0 and group_leave[g] == 1:
                a = g * gsize + 1
                from_i[g] = ax[a] // N
                from_j[g] = ay[a] // N
                for m in range(gsize):
                    a = g * gsize + 1 + m
                    forager[ax[a], ay[a]] = 0
                    visits[a] += 1
                travelling[g] = 1
                travel_left[g] = tau

        # ---------- 6. searchers move (all at the same time) and eat ----------
        for k in range(n_movers):
            a = movers[k]
            if target_x[a] != ax[a] or target_y[a] != ay[a]:
                forager[ax[a], ay[a]] = 0
        for k in range(n_movers):
            a = movers[k]
            x = target_x[a]
            y = target_y[a]
            forager[x, y] = a
            ax[a] = x
            ay[a] = y
            clock[a] += 1
            search_time[a] += 1
            if food_present[x, y] == 1:                     # capture
                food_present[x, y] = 0
                food_eaten[a] += 1
                clock[a] = 0                                # GUT clock reset
                regrow_x[last] = x
                regrow_y[last] = y
                regrow_t[last] = t + regrowth_time
                last = (last + 1) % size_q
                n_waiting += 1

        # ---------- 7. travelling groups: one more step on the way ----------
        for g in range(G):
            if travelling[g] == 1:
                travel_left[g] -= 1
                for m in range(gsize):
                    travel_time[g * gsize + 1 + m] += 1

    # net energy rate of every forager (forager numbers start at 1)
    rates = (food_eaten[1:] * Ef - Es * search_time[1:] - Et * travel_time[1:]) / steps

    return (np.mean(rates), np.sum(food_eaten[1:]), np.sum(visits[1:]),
            np.sum(search_time[1:]), np.sum(travel_time[1:]))



# =====================================================
# Run n_runs realizations at one threshold
# =====================================================
@njit(cache=True)
def run_threshold(T, gsize, Ef, Es, n_runs):
    rates = np.zeros(n_runs)
    food = 0.0
    vis = 0.0
    search = 0.0
    travel = 0.0
    for run in range(n_runs):
        r, f, v, st, tt = simulate(T, gsize, Ef, Es, run + 1234)
        rates[run] = r
        food += f
        vis += v
        search += st
        travel += tt
    mean_rate = np.mean(rates)
    var = 0.0
    for run in range(n_runs):
        var += (rates[run] - mean_rate) ** 2
    std_rate = np.sqrt(var / (n_runs - 1))
    return mean_rate, std_rate, food, vis, search, travel


# =====================================================
# One line of output for threshold T
# =====================================================
def make_row(Ef, Es, gsize, T, res, n_runs):
    rate, rate_std, food, vis, search, travel = res
    n_tot = A * n_runs                           # number of forager-runs
    food_pf = food / n_tot                       # captures per forager
    visits_pf = vis / n_tot                      # patch visits per forager
    travel_frac = travel / (n_tot * steps)       # fraction of time spent travelling
    if search > 0:
        capture_rate = food / search             # captures per search step
    else:
        capture_rate = 0.0
    if vis > 0:
        food_per_visit = food / vis
        stay_per_visit = search / vis
    else:                                        # never left: the whole run is one visit
        food_per_visit = food_pf
        stay_per_visit = search / n_tot
    return [Ef, Es, Ef / Es, gsize, T, rate, rate_std,
            food_pf, visits_pf, capture_rate, food_per_visit, stay_per_visit,
            Ef * food_per_visit, Es * stay_per_visit, Et * tau, travel_frac, n_runs]


# =====================================================
# Best threshold for one environment and one strategy
# =====================================================
def find_best_T(Ef, Es, gsize, name):

    # 1. coarse scan
    coarse = []
    for T in T_coarse:
        coarse.append(list(run_threshold(T, gsize, Ef, Es, n_coarse)))
    best_c = 0
    for i in range(len(T_coarse)):
        if coarse[i][0] > coarse[best_c][0]:
            best_c = i
    if best_c == len(T_coarse) - 1:
        print(f"WARNING [{name}]: optimum at upper edge for Ef={Ef:.2f}, Es={Es:.2f}", flush=True)

    # 2. fine scan between the neighbours of the coarse best
    lo = T_coarse[max(best_c - 1, 0)]
    hi = T_coarse[min(best_c + 1, len(T_coarse) - 1)]
    T_fine = np.unique(np.round(np.linspace(lo, hi, n_fine_points)).astype(np.int64))
    fine = []
    for T in T_fine:
        fine.append(list(run_threshold(int(T), gsize, Ef, Es, n_realizations)))
    best_f = 0
    for i in range(len(T_fine)):
        if fine[i][0] > fine[best_f][0]:
            best_f = i

    # all scanned thresholds, sorted by T (coarse before fine for the same T)
    rows = []
    for i in range(len(T_coarse)):
        rows.append((T_coarse[i], coarse[i], n_coarse))
    for i in range(len(T_fine)):
        rows.append((int(T_fine[i]), fine[i], n_realizations))
    rows.sort(key=lambda r: (r[0], r[2]))

    return int(T_fine[best_f]), fine[best_f], rows


def worker(task):
    Ef, Es, name, gsize = task
    t0 = time.time()
    print(f"START {name} Ef={Ef:.2f}, Es={Es:.2f}", flush=True)
    T_best, res_best, rows = find_best_T(Ef, Es, gsize, name)
    best_row = make_row(Ef, Es, gsize, T_best, res_best, n_realizations)
    all_rows = []
    for (T, res, n) in rows:
        all_rows.append(make_row(Ef, Es, gsize, T, res, n))
    print(f"DONE {name} Ef={Ef:.2f}, Es={Es:.2f}: T_opt={T_best} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return name, best_row, all_rows


# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":

    print(f"Food distribution: {tag}", flush=True)

    # one task per environment and strategy
    tasks = []
    for Ef in Ef_values:
        for Es in Es_values:
            tasks.append((Ef, Es, "GUT", 1))
            tasks.append((Ef, Es, "CGUT", foragers_per_patch))

    header = ("Ef Es Ef_over_Es group_size T_opt Mean_rate Rate_std "
              "Food_per_forager Visits_per_forager Capture_rate_per_search_step "
              "Food_per_visit Stay_per_visit Gain_per_visit "
              "Search_cost_per_visit Travel_cost_per_visit Travel_fraction n_realizations "
              "(group_size 1 = GUT, group_size 3 = CGUT)")

    best_GUT = []
    best_CGUT = []
    all_data = []
    start = time.time()
    done = 0
    with mp.Pool(n_cores) as pool:
        for name, best_row, all_rows in pool.imap_unordered(worker, tasks):
            if name == "GUT":
                best_GUT.append(best_row)
            else:
                best_CGUT.append(best_row)
            all_data.extend(all_rows)
            done += 1
            el = time.time() - start
            print(f"=== {done}/{len(tasks)} done ({100*done/len(tasks):.1f}%), "
                  f"elapsed {el/3600:.2f} h, ETA {el/done*(len(tasks)-done)/3600:.2f} h ===", flush=True)
            if done % 50 == 0:                       # save partial results now and then
                np.savetxt(f"optimal_TGUT_matrix_{tag}_partial.txt", np.array(best_GUT), header=header)
                np.savetxt(f"optimal_TCGUT_matrix_{tag}_partial.txt", np.array(best_CGUT), header=header)
                np.savetxt(f"full_T_GUT_CGUT_{tag}_partial.txt", np.array(all_data), header=header)

    np.savetxt(f"optimal_TGUT_matrix_{tag}.txt", np.array(best_GUT), header=header)
    np.savetxt(f"optimal_TCGUT_matrix_{tag}.txt", np.array(best_CGUT), header=header)
    np.savetxt(f"full_T_GUT_CGUT_{tag}.txt", np.array(all_data), header=header)
    print("Done.")
