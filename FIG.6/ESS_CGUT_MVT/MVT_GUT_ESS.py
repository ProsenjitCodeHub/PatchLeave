#=================  Invasion analysis: MVT against GUT / CGUT  =================
import sys
import time
import numpy as np
from numba import njit
import multiprocessing as mp

# =====================
# CHOICES
# =====================
tag = "B"           # food: B = binomial, P = Poisson, NB = negative binomial
heur = "CGUT"       # heuristic: GUT or CGUT
if len(sys.argv) > 1:
    tag = sys.argv[1]
if len(sys.argv) > 2:
    heur = sys.argv[2]

if tag == "B":
    dist = 0
elif tag == "P":
    dist = 1
else:
    dist = 2

if heur == "GUT":
    hsize = 1           # GUT foragers decide alone
else:
    hsize = 3           # CGUT foragers move in groups of 3

# =====================
# PARAMETERS
# =====================
N1 = 100
N = 15
tau = 100
foragers_per_patch = 3
regrowth_time = 500
steps = 100000
p = 0.01
Et = 0.01

mutant_fraction = 0.001
batch = 10
max_rounds = 3
n_cores = 32

L = N1 * N
NP = N1 * N1
A = NP * foragers_per_patch
n_mut_foragers = int(round(mutant_fraction * A))
n_mut_blocks = n_mut_foragers // hsize
N_MAX = N * N
M_MAX = 20

HEU = 0
MVT = 1


patch_x = np.zeros(NP, dtype=np.int64)
patch_y = np.zeros(NP, dtype=np.int64)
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
    start = np.random.randint(4)
    for s in range(4):
        r = (start + s) % 4
        if r == 0:
            px = ((i + 1) % N1) * N
            py = j * N
        elif r == 1:
            px = ((i - 1) % N1) * N
            py = j * N
        elif r == 2:
            px = i * N
            py = ((j + 1) % N1) * N
        else:
            px = i * N
            py = ((j - 1) % N1) * N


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


        n_free = 0
        for x in range(px, px + N):
            for y in range(py, py + N):
                if forager[x, y] == 0:
                    free_x[n_free] = x
                    free_y[n_free] = y
                    n_free += 1
        if n_free >= size:
            for k in range(size):
                r2 = k + np.random.randint(n_free - k)
                tmpx = free_x[k]
                tmpy = free_y[k]
                free_x[k] = free_x[r2]
                free_y[k] = free_y[r2]
                free_x[r2] = tmpx
                free_y[r2] = tmpy
                out_x[k] = free_x[k]
                out_y[k] = free_y[k]
            return True
    return False


# =====================================================
# One simulation of a mixed population
# =====================================================

@njit(cache=True)
def simulate(Ef, Es, T_h, E_star, qtab, res_type, n_mut, hsize, dist, seed):

    np.random.seed(seed)

    food_present = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)
    claimed = np.zeros((L, L), dtype=np.int8)
    patch_food = np.zeros(NP, dtype=np.int32)
    patch_cnt = np.zeros(NP, dtype=np.int32)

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
            patch_food[k] = F

    # food regrow
    
    size_q = n_food_total + 1
    regrow_x = np.empty(size_q, dtype=np.int64)
    regrow_y = np.empty(size_q, dtype=np.int64)
    regrow_t = np.empty(size_q, dtype=np.int64)
    first = 0
    last = 0
    n_waiting = 0

    
    ax = np.empty(A + 1, dtype=np.int64)
    ay = np.empty(A + 1, dtype=np.int64)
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
        patch_cnt[k] = foragers_per_patch


    ftype = np.full(A + 1, res_type, dtype=np.int8)
    n_blocks = A // hsize
    mut_blocks = np.random.choice(n_blocks, n_mut, replace=False)
    for b in mut_blocks:
        for m in range(hsize):
            ftype[b * hsize + 1 + m] = 1 - res_type


    unit_first = np.empty(A, dtype=np.int64)
    unit_size = np.empty(A, dtype=np.int64)
    unit_type = np.empty(A, dtype=np.int8)
    nU = 0
    for b in range(n_blocks):
        a0 = b * hsize + 1
        if ftype[a0] == HEU:
            unit_first[nU] = a0
            unit_size[nU] = hsize
            unit_type[nU] = HEU
            nU += 1
        else:
            for m in range(hsize):
                unit_first[nU] = a0 + m
                unit_size[nU] = 1
                unit_type[nU] = MVT
                nU += 1

    travelling = np.zeros(nU, dtype=np.int8)
    travel_left = np.zeros(nU, dtype=np.int64)
    from_i = np.zeros(nU, dtype=np.int64)
    from_j = np.zeros(nU, dtype=np.int64)
    leave = np.zeros(nU, dtype=np.int8)

    clock = np.zeros(A + 1, dtype=np.int64)
    decided = np.zeros(A + 1, dtype=np.int8)
    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    search_time = np.zeros(A + 1)
    travel_time = np.zeros(A + 1)

    target_x = np.empty(A + 1, dtype=np.int64)
    target_y = np.empty(A + 1, dtype=np.int64)
    used_x = np.empty(A + 1, dtype=np.int64)
    used_y = np.empty(A + 1, dtype=np.int64)
    movers = np.empty(A, dtype=np.int64)
    free_x = np.empty(N * N, dtype=np.int64)
    free_y = np.empty(N * N, dtype=np.int64)
    out_x = np.empty(foragers_per_patch, dtype=np.int64)
    out_y = np.empty(foragers_per_patch, dtype=np.int64)
    nx = np.empty(4, dtype=np.int64)
    ny = np.empty(4, dtype=np.int64)

    for t in range(steps):

        # ---------- regrowth ----------
        
        while n_waiting > 0 and regrow_t[first] <= t:
            x = regrow_x[first]
            y = regrow_y[first]
            food_present[x, y] = 1
            patch_food[(x // N) * N1 + (y // N)] += 1
            first = (first + 1) % size_q
            n_waiting -= 1

        # ---------- arrivals ----------
        
        for u in range(nU):
            if travelling[u] == 1 and travel_left[u] <= 0:
                ok = find_landing_sites(forager, from_i[u], from_j[u], unit_size[u],
                                        out_x, out_y, free_x, free_y)
                if ok:
                    travelling[u] = 0
                    for m in range(unit_size[u]):
                        a = unit_first[u] + m
                        x = out_x[m]
                        y = out_y[m]
                        forager[x, y] = a
                        ax[a] = x
                        ay[a] = y
                        clock[a] = 0
                        decided[a] = 0
                        k = (x // N) * N1 + (y // N)
                        patch_cnt[k] += 1
                        if food_present[x, y] == 1:
                            food_present[x, y] = 0
                            patch_food[k] -= 1
                            food_eaten[a] += 1
                            regrow_x[last] = x
                            regrow_y[last] = y
                            regrow_t[last] = t + regrowth_time
                            last = (last + 1) % size_q
                            n_waiting += 1


        for u in range(nU):
            leave[u] = 0
            if travelling[u] == 1:
                continue
            a0 = unit_first[u]

            if unit_type[u] == HEU:

                votes = 0
                for m in range(unit_size[u]):
                    a = a0 + m
                    if clock[a] >= T_h:
                        decided[a] = 1
                    votes += decided[a]
                if 2 * votes >= unit_size[u]:
                    leave[u] = 1
            else:
*
                k = (ax[a0] // N) * N1 + (ay[a0] // N)
                n = patch_food[k]
                m_ = patch_cnt[k]
                if n > N_MAX:
                    n = N_MAX
                if m_ > M_MAX:
                    m_ = M_MAX
                if m_ < 1:
                    m_ = 1
                if Ef * qtab[n, m_] - Es <= E_star:
                    leave[u] = 1

            if leave[u] == 1:
                continue


            for m in range(unit_size[u]):
                a = a0 + m
                x = ax[a]
                y = ay[a]
                target_x[a] = x
                target_y[a] = y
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
                    r = np.random.randint(n_empty)
                    for d in range(4):
                        if forager[nx[d], ny[d]] == 0:
                            if r == 0:
                                target_x[a] = nx[d]
                                target_y[a] = ny[d]
                                break
                            r -= 1

        n_movers = 0
        for u in range(nU):
            if travelling[u] == 0 and leave[u] == 0:
                for m in range(unit_size[u]):
                    movers[n_movers] = unit_first[u] + m
                    n_movers += 1
                    
        for k in range(n_movers - 1, 0, -1): 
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
            else:
                target_x[a] = ax[a]
                target_y[a] = ay[a]
                
        for k in range(n_used):
            claimed[used_x[k], used_y[k]] = 0



        for u in range(nU):
            if travelling[u] == 0 and leave[u] == 1:
                a0 = unit_first[u]
                from_i[u] = ax[a0] // N
                from_j[u] = ay[a0] // N
                for m in range(unit_size[u]):
                    a = a0 + m
                    forager[ax[a], ay[a]] = 0
                    visits[a] += 1
                patch_cnt[from_i[u] * N1 + from_j[u]] -= unit_size[u]
                travelling[u] = 1
                travel_left[u] = tau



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
            if food_present[x, y] == 1:
                food_present[x, y] = 0
                patch_food[(x // N) * N1 + (y // N)] -= 1
                food_eaten[a] += 1
                clock[a] = 0
                regrow_x[last] = x
                regrow_y[last] = y
                regrow_t[last] = t + regrowth_time
                last = (last + 1) % size_q
                n_waiting += 1


        for u in range(nU):
            if travelling[u] == 1:
                travel_left[u] -= 1
                for m in range(unit_size[u]):
                    travel_time[unit_first[u] + m] += 1


    rates = (food_eaten * Ef - Es * search_time - Et * travel_time) / steps
    out = np.zeros((2, 6))
    for a in range(1, A + 1):
        if ftype[a] == res_type:
            g = 0
        else:
            g = 1
        out[g, 0] += rates[a]
        out[g, 1] += food_eaten[a]
        out[g, 2] += visits[a]
        out[g, 3] += search_time[a]
        out[g, 4] += travel_time[a]
        out[g, 5] += 1
    return out




@njit(cache=True)
def run_batch(Ef, Es, T_h, E_star, qtab, res_type, n_mut, hsize, dist, seed_start, n_runs):
    stats = np.zeros((n_runs, 13))
    for run in range(n_runs):
        out = simulate(Ef, Es, T_h, E_star, qtab, res_type, n_mut, hsize, dist, seed_start + run)
        res_rate = out[0, 0] / out[0, 5]
        mut_rate = out[1, 0] / out[1, 5]
        stats[run, 0] = res_rate
        stats[run, 1:6] = out[0, 1:6]
        stats[run, 6] = mut_rate
        stats[run, 7:12] = out[1, 1:6]
        stats[run, 12] = mut_rate - res_rate
    return stats


# =====================================================
# Averages for one group (residents or mutants)
# =====================================================

def group_summary(rate, food, vis, search, travel, n, Ef, Es):
    people = np.sum(n)
    food_pf = np.sum(food) / people
    visits_pf = np.sum(vis) / people
    if np.sum(search) > 0:
        capture_rate = np.sum(food) / np.sum(search)
    else:
        capture_rate = 0.0
    travel_frac = np.sum(travel) / (people * steps)
    if np.sum(vis) > 0:
        food_per_visit = np.sum(food) / np.sum(vis)
        stay_per_visit = np.sum(search) / np.sum(vis)
    else:
        food_per_visit = food_pf
        stay_per_visit = np.sum(search) / people
    return [np.mean(rate), np.std(rate, ddof=1),
            food_pf, visits_pf, capture_rate, food_per_visit, stay_per_visit,
            Ef * food_per_visit, Es * stay_per_visit, Et * tau, travel_frac]




def invasion_test(Ef, Es, T_h, E_star, qtab, res_type):

    if res_type == MVT:
        name = heur + " invading MVT"
    else:
        name = "MVT invading " + heur

    samples = []
    decision = 0
    mean_delta = 0.0
    se_delta = 0.0
    rounds = 0

    for rnd in range(max_rounds):
        rounds = rnd + 1
        seed_start = 1234 + 10000 * n_mut_blocks + batch * rnd
        samples.append(run_batch(Ef, Es, T_h, E_star, qtab, res_type,
                                 n_mut_blocks, hsize, dist, seed_start, batch))

        s = np.vstack(samples)
        mean_delta = np.mean(s[:, 12])
        se_delta = np.std(s[:, 12], ddof=1) / np.sqrt(len(s))
        print(f"  {name} | F={Ef:.3f} Es={Es:.3f} round {rounds}: "
              f"delta={mean_delta:.5f} SE={se_delta:.5f} (n={len(s)})", flush=True)

        if mean_delta > 2 * se_delta:
            decision = 1
            break
        if mean_delta < -2 * se_delta:
            decision = -1
            break

    s = np.vstack(samples)
    residents = group_summary(s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5], Ef, Es)
    mutants = group_summary(s[:, 6], s[:, 7], s[:, 8], s[:, 9], s[:, 10], s[:, 11], Ef, Es)
    detail = [Ef, Es, res_type, n_mut_blocks, len(s), mean_delta, se_delta] + residents + mutants
    rates = [np.mean(s[:, 0]), np.std(s[:, 0], ddof=1), np.mean(s[:, 6]), np.std(s[:, 6], ddof=1)]
    return decision, mean_delta, se_delta, rounds, detail, rates




def worker(task):
    Ef, Es, T_h, E_star, qtab = task
    t0 = time.time()
    print(f"START F={Ef:.3f} Es={Es:.3f} (T_{heur}={T_h:.0f}, E*={E_star:.4f})", flush=True)

    h_inv, d1, se1, r1, detail1, rates1 = invasion_test(Ef, Es, T_h, E_star, qtab, MVT)
    m_inv, d2, se2, r2, detail2, rates2 = invasion_test(Ef, Es, T_h, E_star, qtab, HEU)

    outcome = 0
    if h_inv == -1 and m_inv == 1:
        outcome = 1
    if h_inv == 1 and m_inv == -1:
        outcome = 2
    if h_inv == -1 and m_inv == -1:
        outcome = 3
    if h_inv == 1 and m_inv == 1:
        outcome = 4

    print(f"DONE F={Ef:.3f} Es={Es:.3f}: outcome={outcome} "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)

    summary_row = [Ef, Es, T_h, E_star, h_inv, m_inv, outcome,
                   d1, se1, r1, d2, se2, r2] + rates1 + rates2
    return summary_row, [detail1, detail2]


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    print(f"{heur} vs MVT, food {tag}: {n_mut_foragers} mutants of {A} foragers", flush=True)
    if n_mut_foragers % hsize != 0 or n_mut_foragers < hsize:
        print("The number of mutants must be a multiple of the group size.")
        sys.exit()

    heur_table = np.loadtxt(f"optimal_T{heur}_matrix_{tag}.txt", ndmin=2)
    mvt_table = np.loadtxt(f"MVT_matrix_{tag}.txt", ndmin=2)
    qtab = np.loadtxt("q_table.txt")

    # environments that are in both tables: threshold from column 4, E* from column 4
    tasks = []
    for row in heur_table:
        Ef = round(row[0], 6)
        Es = round(row[1], 6)
        for mrow in mvt_table:
            if round(mrow[0], 6) == Ef and round(mrow[1], 6) == Es:
                tasks.append((Ef, Es, row[4], mrow[4], qtab))
                break
    tasks.sort(key=lambda task: (task[0], task[1]))
    print(len(tasks), "environments", flush=True)

    H = heur
    summary_header = (f"Ef Es T_{H} E_star {H}_invades_MVT MVT_invades_{H} outcome "
                      f"delta_{H}_into_MVT SE_{H}_into_MVT rounds_{H}_into_MVT "
                      f"delta_MVT_into_{H} SE_MVT_into_{H} rounds_MVT_into_{H} "
                      f"MVTres_rate MVTres_std {H}mut_rate {H}mut_std "
                      f"{H}res_rate {H}res_std MVTmut_rate MVTmut_std "
                      f"(outcome: 1 MVT-only ESS, 2 {H}-only ESS, 3 bistable, 4 coexistence, 0 undecided)")
    cols = ["rate", "rate_std", "food_per_forager", "visits_per_forager",
            "capture_rate_per_search_step", "food_per_visit", "stay_per_visit",
            "gain_per_visit", "search_cost_per_visit", "travel_cost_per_visit", "travel_fraction"]
    details_header = f"Ef Es resident_type(0={H},1=MVT) n_mut_units n_realizations delta_mean delta_se"
    for c in cols:
        details_header += " res_" + c
    for c in cols:
        details_header += " mut_" + c

    summary = []
    details = []
    start = time.time()
    done = 0
    with mp.Pool(n_cores) as pool:
        for summary_row, detail_rows in pool.imap_unordered(worker, tasks):
            summary.append(summary_row)
            details.extend(detail_rows)
            done += 1
            el = time.time() - start
            print(f"{done}/{len(tasks)} done, {el/3600:.2f} h, "
                  f"ETA {el/done*(len(tasks)-done)/3600:.2f} h", flush=True)
            if done % 50 == 0:
                np.savetxt(f"Invasion_results_MVT_{H}_{tag}_partial.txt", np.array(summary), header=summary_header)
                np.savetxt(f"Detailed_rates_MVT_{H}_{tag}_partial.txt", np.array(details), header=details_header)

    np.savetxt(f"Invasion_results_MVT_{H}_{tag}.txt", np.array(summary), header=summary_header)
    # np.savetxt(f"Detailed_rates_MVT_{H}_{tag}.txt", np.array(details), header=details_header)
    print("Done.")
