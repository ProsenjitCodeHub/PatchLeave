#======================  optimal GUT and CGUT thresholds with explicit travel time  ======================

import numpy as np
from numba import njit
import multiprocessing as mp
import time

# ===============
# PARAMETERS
# ===============


N1 = 10
N = 15
tau = 100
foragers_per_patch = 3
regrowth_time = 500
steps = 100000
p = 0.3
Et = 0.01
n_realizations = 10

L = N1 * N
NP = N1 * N1
NFP = foragers_per_patch
A = NP * NFP 

MODES = [("GUT", 1), ("CGUT", NFP)]

patch_positions = np.zeros((NP, 2), dtype=np.int32)
idx = 0
for i in range(N1):
    for j in range(N1):
        patch_positions[idx, 0] = i * N
        patch_positions[idx, 1] = j * N
        idx += 1


# =========================================================
# DESTINATION ON ARRIVAL
# =========================================================

@njit(cache=True)
def neighbour_patch_origin(i, j, r):
    if r == 0:
        pi = (i + 1) % N1; pj = j
    elif r == 1:
        pi = (i - 1) % N1; pj = j
    elif r == 2:
        pi = i; pj = (j + 1) % N1
    else:
        pi = i; pj = (j - 1) % N1
    return pi * N, pj * N


@njit(cache=True)
def choose_group_destination(forager, i, j, size, free_x, free_y, out_x, out_y):

    start = np.random.randint(4)
    for s in range(4):
        px, py = neighbour_patch_origin(i, j, (start + s) % 4)

        got = 0
        tries = 0
        
        while got < size and tries < 50 * size:
            tries += 1
            x = np.random.randint(px, px + N)
            y = np.random.randint(py, py + N)
            if forager[x, y] != 0:
                continue
            dup = False
            
            for k in range(got):
                if out_x[k] == x and out_y[k] == y:
                    dup = True
                    break
            if not dup:
                out_x[got] = x
                out_y[got] = y
                got += 1
        if got == size:
            return True


        cnt = 0
        for x in range(px, px + N):
            for y in range(py, py + N):
                if forager[x, y] == 0:
                    free_x[cnt] = x
                    free_y[cnt] = y
                    cnt += 1
                    
        if cnt >= size:
            for k in range(size):
                r = k + np.random.randint(cnt - k)
                tx = free_x[k]; ty = free_y[k]
                free_x[k] = free_x[r]; free_y[k] = free_y[r]
                free_x[r] = tx; free_y[r] = ty
                out_x[k] = free_x[k]
                out_y[k] = free_y[k]
            return True
            
    return False



@njit(cache=True)
def simulate_one(T_leave, gsize, Ef, Es, seed):

    np.random.seed(seed)
    G = A // gsize

    food_present = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)
    claimed = np.zeros((L, L), dtype=np.int8)

    # ---------- food (negative binomial) ----------
    
    mu = N * N * p
    disp = 1
    p_nb = disp / (disp + mu)
    n_food_total = 0
    for k in range(NP):
        x0 = patch_positions[k, 0]
        y0 = patch_positions[k, 1]
        # F = np.random.binomial(N*N, p)
        # F = np.random.poisson(mu)
        F = np.random.negative_binomial(disp, p_nb)
        if F > N * N:
            F = N * N
        if F > 0:
            chosen = np.random.choice(N * N, F, replace=False)
            for c in chosen:
                food_present[x0 + c // N, y0 + c % N] = 1
            n_food_total += F

    cap = n_food_total + 1
    qx = np.empty(cap, dtype=np.int32)
    qy = np.empty(cap, dtype=np.int32)
    qt = np.empty(cap, dtype=np.int64)
    head = 0
    tail = 0
    qsize = 0

    # ---------- agents: NFP per patch; forager a is in group (a-1)//gsize ----------
    ax = np.empty(A + 1, dtype=np.int32)
    ay = np.empty(A + 1, dtype=np.int32)
    tim = np.zeros(A + 1, dtype=np.int64)        # GUT clock: time since arrival / last capture
    decided = np.zeros(A + 1, dtype=np.int8)     # 1 = member has decided to leave
    a = 1
    for k in range(NP):
        x0 = patch_positions[k, 0]
        y0 = patch_positions[k, 1]
        chosen = np.random.choice(N * N, NFP, replace=False)
        for c in chosen:
            x = x0 + c // N
            y = y0 + c % N
            forager[x, y] = a
            ax[a] = x
            ay[a] = y
            a += 1

    # travel state (per group; all members of a group travel together)
    travelling = np.zeros(G, dtype=np.int8)
    travel_left = np.zeros(G, dtype=np.int64)
    origin_i = np.zeros(G, dtype=np.int32)
    origin_j = np.zeros(G, dtype=np.int32)

    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    patch_time = np.zeros(A + 1)                 # time steps spent in patches (searching)
    travel_time = np.zeros(A + 1)                # time steps spent travelling

    tx_arr = np.empty(A + 1, dtype=np.int32)
    ty_arr = np.empty(A + 1, dtype=np.int32)
    group_leave = np.zeros(G, dtype=np.int8)
    touched_x = np.empty(A + 1, dtype=np.int32)
    touched_y = np.empty(A + 1, dtype=np.int32)
    units = np.empty(A, dtype=np.int64)
    free_x = np.empty(N * N, dtype=np.int32)
    free_y = np.empty(N * N, dtype=np.int32)
    out_x = np.empty(NFP, dtype=np.int32)
    out_y = np.empty(NFP, dtype=np.int32)

    for t in range(steps):

        # ---------- food regrowth ----------
        while qsize > 0 and qt[head] <= t:
            food_present[qx[head], qy[head]] = 1
            head = (head + 1) % cap
            qsize -= 1

        # ---------- arrivals: groups whose travel is over enter a neighbouring patch ----------
        for g in range(G):
            if travelling[g] == 1 and travel_left[g] <= 0:
                ok = choose_group_destination(forager, origin_i[g], origin_j[g], gsize,
                                              free_x, free_y, out_x, out_y)
                if ok:
                    travelling[g] = 0
                    a0 = g * gsize + 1
                    for m in range(gsize):
                        a = a0 + m
                        x = out_x[m]
                        y = out_y[m]
                        forager[x, y] = a
                        ax[a] = x
                        ay[a] = y
                        tim[a] = 0
                        decided[a] = 0
                        if food_present[x, y] == 1:      # lands on a food item
                            food_present[x, y] = 0
                            food_eaten[a] += 1
                            qx[tail] = x
                            qy[tail] = y
                            qt[tail] = t + regrowth_time
                            tail = (tail + 1) % cap
                            qsize += 1
                # else: all neighbours too full, the group keeps travelling one more step

        # ---------- Phase 1: decisions, majority rule, within-patch proposals ----------
        for g in range(G):
            if travelling[g] == 1:
                group_leave[g] = 0
                continue
            a0 = g * gsize + 1
            n_dec = 0
            for a in range(a0, a0 + gsize):
                if tim[a] >= T_leave:
                    decided[a] = 1                       # decision is kept
                n_dec += decided[a]
            group_leave[g] = 1 if 2 * n_dec >= gsize else 0   # at least half decided

            for a in range(a0, a0 + gsize):
                x = ax[a]
                y = ay[a]
                tx_arr[a] = x
                ty_arr[a] = y
                if group_leave[g] == 1:
                    continue
                # search within the patch: random empty neighbour
                x0 = (x // N) * N
                y0 = (y // N) * N
                lx = x - x0
                ly = y - y0
                n0x = x0 + (lx + 1) % N; n0y = y
                n1x = x0 + (lx - 1) % N; n1y = y
                n2x = x;                 n2y = y0 + (ly + 1) % N
                n3x = x;                 n3y = y0 + (ly - 1) % N
                e0 = 1 if forager[n0x, n0y] == 0 else 0
                e1 = 1 if forager[n1x, n1y] == 0 else 0
                e2 = 1 if forager[n2x, n2y] == 0 else 0
                e3 = 1 if forager[n3x, n3y] == 0 else 0
                ne = e0 + e1 + e2 + e3
                if ne > 0:
                    r = np.random.randint(ne)
                    done = False
                    if e0 == 1:
                        if r == 0:
                            tx_arr[a] = n0x; ty_arr[a] = n0y; done = True
                        else:
                            r -= 1
                    if (not done) and e1 == 1:
                        if r == 0:
                            tx_arr[a] = n1x; ty_arr[a] = n1y; done = True
                        else:
                            r -= 1
                    if (not done) and e2 == 1:
                        if r == 0:
                            tx_arr[a] = n2x; ty_arr[a] = n2y; done = True
                        else:
                            r -= 1
                    if (not done) and e3 == 1:
                        tx_arr[a] = n3x; ty_arr[a] = n3y

        # ---------- Phase 2: resolve conflicts among searching foragers (random order) ----------
        nu = 0
        for g in range(G):
            if travelling[g] == 0 and group_leave[g] == 0:
                a0 = g * gsize + 1
                for a in range(a0, a0 + gsize):
                    units[nu] = a
                    nu += 1
        for k in range(nu - 1, 0, -1):
            r = np.random.randint(k + 1)
            tmp = units[k]; units[k] = units[r]; units[r] = tmp

        nt = 0
        for k in range(nu):
            a = units[k]
            x = ax[a]; y = ay[a]
            tx = tx_arr[a]; ty = ty_arr[a]
            if tx == x and ty == y:
                continue
            if claimed[tx, ty] == 0:
                claimed[tx, ty] = 1
                touched_x[nt] = tx; touched_y[nt] = ty; nt += 1
            else:                                        # lost the pixel: stay put
                tx_arr[a] = x
                ty_arr[a] = y
        for k in range(nt):
            claimed[touched_x[k], touched_y[k]] = 0

        # ---------- Phase 3: departures and moves ----------
        # departing groups leave the habitat and start travelling
        for g in range(G):
            if travelling[g] == 0 and group_leave[g] == 1:
                a0 = g * gsize + 1
                origin_i[g] = ax[a0] // N
                origin_j[g] = ay[a0] // N
                for a in range(a0, a0 + gsize):
                    forager[ax[a], ay[a]] = 0
                    visits[a] += 1
                travelling[g] = 1
                travel_left[g] = tau

        # searching foragers move simultaneously
        for k in range(nu):
            a = units[k]
            if tx_arr[a] != ax[a] or ty_arr[a] != ay[a]:
                forager[ax[a], ay[a]] = 0
        for k in range(nu):
            a = units[k]
            x = tx_arr[a]
            y = ty_arr[a]
            forager[x, y] = a
            ax[a] = x
            ay[a] = y
            tim[a] += 1
            patch_time[a] += 1
            if food_present[x, y] == 1:                  # food capture
                food_present[x, y] = 0
                food_eaten[a] += 1
                tim[a] = 0                               # GUT clock reset (decision kept)
                qx[tail] = x
                qy[tail] = y
                qt[tail] = t + regrowth_time
                tail = (tail + 1) % cap
                qsize += 1

        # ---------- travelling groups: one more step of travel ----------
        for g in range(G):
            if travelling[g] == 1:
                travel_left[g] -= 1
                a0 = g * gsize + 1
                for a in range(a0, a0 + gsize):
                    travel_time[a] += 1

    # long-term rate: net energy over total time (travel time is part of the steps)
    rates = (food_eaten[1:] * Ef - Es * patch_time[1:] - Et * travel_time[1:]) / steps

    return (np.mean(rates), np.sum(food_eaten[1:]), np.sum(visits[1:]),
            np.sum(patch_time[1:]), np.sum(travel_time[1:]))


# ===== REALIZATIONS FOR ONE THRESHOLD =====

@njit(cache=True)
def run_realizations(T_leave, gsize, Ef, Es, n_runs):

    rates = np.zeros(n_runs)
    food = 0.0
    vis = 0.0
    ptime = 0.0
    ttime = 0.0
    for run in range(n_runs):
        r, f, v, pt, tt = simulate_one(T_leave, gsize, Ef, Es, run + 1234)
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


def run_T_with_progress(T_values, gsize, Ef, Es, label, n_runs):
    out = np.zeros((len(T_values), 6))
    for i in range(len(T_values)):
        t0 = time.time()
        out[i, :] = run_realizations(T_values[i], gsize, Ef, Es, n_runs)
        print(f"  [{label}] Ef={Ef:.2f}, Es={Es:.2f}: T={T_values[i]} "
              f"({i+1}/{len(T_values)}), rate={out[i,0]:.4f}, "
              f"{time.time()-t0:.1f} s", flush=True)
    return out


# ===== SEARCH FOR THE OPTIMAL THRESHOLD =====
# Coarse scan on a roughly logarithmic grid with few realizations,
# then a fine scan between the neighbours of the coarse optimum with all realizations.

T_COARSE = np.array([0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150,
                     200, 300, 500, 700, 1000, 1500, 2000])
N_COARSE = 5                    # realizations per threshold in the coarse scan
N_FINE_POINTS = 11              # thresholds in the fine scan


def find_optimal_T(Ef, Es, gsize, label):

    res_coarse = run_T_with_progress(T_COARSE, gsize, Ef, Es, label + " coarse", N_COARSE)
    i_best = int(np.argmax(res_coarse[:, 0]))

    if i_best == len(T_COARSE) - 1:
        print(f"WARNING [{label}]: optimum at upper edge for Ef={Ef:.2f}, Es={Es:.2f}",
              flush=True)

    lo = T_COARSE[max(i_best - 1, 0)]
    hi = T_COARSE[min(i_best + 1, len(T_COARSE) - 1)]
    T_fine = np.unique(np.round(np.linspace(lo, hi, N_FINE_POINTS)).astype(np.int64))
    res_fine = run_T_with_progress(T_fine, gsize, Ef, Es, label + " fine", n_realizations)
    j_best = int(np.argmax(res_fine[:, 0]))

    rows = []
    for i in range(len(T_COARSE)):
        rows.append((T_COARSE[i], res_coarse[i, :], N_COARSE))
    for i in range(len(T_fine)):
        rows.append((T_fine[i], res_fine[i, :], n_realizations))
    rows.sort(key=lambda r: (r[0], r[2]))

    return T_fine[j_best], res_fine[j_best, :], rows


def make_row(Ef, Es, gsize, T, res, n_runs):

    rate, rate_std, food_tot, visits_tot, ptime_tot, ttime_tot = res
    n_tot = A * n_runs                               # forager-runs
    food_pf = food_tot / n_tot                       # captures per forager
    visits_pf = visits_tot / n_tot                   # patch visits per forager
    travel_frac = ttime_tot / (n_tot * steps)        # fraction of time spent travelling
    capture_rate = food_tot / ptime_tot if ptime_tot > 0 else 0.0   # captures per search step
    if visits_tot > 0:
        food_pv = food_tot / visits_tot              # food per visit
        stay_pv = ptime_tot / visits_tot             # time in patch per visit
    else:
        food_pv = food_pf                            # never left: whole run is one visit
        stay_pv = ptime_tot / n_tot
    return [Ef, Es, Ef / Es, gsize, T, rate, rate_std,
            food_pf, visits_pf, capture_rate, food_pv, stay_pv,
            Ef * food_pv, Es * stay_pv, Et * tau, travel_frac, n_runs]


def worker(params):
    """One task = one environment and one strategy (GUT or CGUT)."""
    Ef, Es, label, gsize = params
    t0 = time.time()
    print(f"START {label} Ef={Ef:.2f}, Es={Es:.2f}", flush=True)
    optimal_T, best_res, rows = find_optimal_T(Ef, Es, gsize, label)
    best_row = make_row(Ef, Es, gsize, optimal_T, best_res, n_realizations)
    all_rows = [make_row(Ef, Es, gsize, T, res, n) for (T, res, n) in rows]
    print(f"DONE {label} Ef={Ef:.2f}, Es={Es:.2f}: T_opt={optimal_T} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    return label, best_row, all_rows


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    Ef_values = np.logspace(np.log10(0.1), np.log10(20), 50)
    Es_values = np.logspace(np.log10(0.1), np.log10(1), 50)

    env_list = [(Ef, Es) for Ef in Ef_values for Es in Es_values]
    #env_list = [(1.075, 0.1), (11.56, 0.1), (20.0, 0.1)]     # quick test

    # one task per environment and strategy, so GUT and CGUT run in parallel
    param_list = [(Ef, Es, label, gsize) for (Ef, Es) in env_list
                  for (label, gsize) in MODES]

    header = ("Ef Es Ef_over_Es group_size T_opt Mean_rate Rate_std "
              "Food_per_forager Visits_per_forager Capture_rate_per_search_step "
              "Food_per_visit Stay_per_visit Gain_per_visit "
              "Search_cost_per_visit Travel_cost_per_visit Travel_fraction n_realizations "
              "(group_size 1 = GUT, group_size %d = CGUT)" % NFP)

    n_total = len(param_list)
    start = time.time()
    best = {"GUT": [], "CGUT": []}
    all_data = []

    with mp.Pool(32) as pool:
        for k, (label, best_row, all_rows) in enumerate(
                pool.imap_unordered(worker, param_list), 1):
            best[label].append(best_row)
            all_data.extend(all_rows)
            elapsed = time.time() - start
            eta = elapsed / k * (n_total - k)
            print(f"=== {k}/{n_total} done ({100*k/n_total:.1f}%), "
                  f"elapsed {elapsed/3600:.2f} h, ETA {eta/3600:.2f} h ===", flush=True)
            if k % 50 == 0:
                np.savetxt("optimal_TGUT_matrix_NB_partial.txt", np.array(best["GUT"]), header=header)
                np.savetxt("optimal_TCGUT_matrix_NB_partial.txt", np.array(best["CGUT"]), header=header)
                np.savetxt("full_T_GUT_CGUT_NB_partial.txt", np.array(all_data), header=header)

    np.savetxt("optimal_TGUT_matrix_NB.txt", np.array(best["GUT"]), header=header)
    np.savetxt("optimal_TCGUT_matrix_NB.txt", np.array(best["CGUT"]), header=header)
    np.savetxt("full_T_GUT_CGUT_NB.txt", np.array(all_data), header=header)
    print("Done.")
