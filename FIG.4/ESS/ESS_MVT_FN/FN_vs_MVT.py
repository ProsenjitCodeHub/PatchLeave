import sys
import time
import numpy as np
from numba import njit
import multiprocessing as mp

heur = "FN"
tag = "B"
if len(sys.argv) > 1:
    tag = sys.argv[1]

if tag == "B":
    dist = 0
elif tag == "P":
    dist = 1
else:
    dist = 2


# parameters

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
n_cores = 8

L = N1 * N
NP = N1 * N1
A = NP * foragers_per_patch
n_mut = int(round(mutant_fraction * A))
N_MAX = N * N
M_MAX = 20

HEU = 0
MVT = 1


# one simulation with residents and mutants

@njit(cache=True)
def simulate(Ef, Es, T_h, E_star, qtab, res_type, n_mut, dist, seed):

    np.random.seed(seed)

    food = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)
    claimed = np.zeros((L, L), dtype=np.int8)
    patch_food = np.zeros(NP, dtype=np.int32)
    patch_cnt = np.zeros(NP, dtype=np.int32)

    # food in the patches
    
    mu = N * N * p
    n_food = 0
    for k in range(NP):
        x0 = (k // N1) * N
        y0 = (k % N1) * N
        if dist == 0:
            F = np.random.binomial(N * N, p)
        elif dist == 1:
            F = np.random.poisson(mu)
        else:
            F = np.random.negative_binomial(1, 1 / (1 + mu))
        if F > N * N:
            F = N * N
        if F > 0:
            cells = np.random.choice(N * N, F, replace=False)
            for c in cells:
                food[x0 + c // N, y0 + c % N] = 1
            n_food += F
            patch_food[k] = F

    # list of eaten food waiting to regrow
    
    qx = np.zeros(n_food + 1, dtype=np.int64)
    qy = np.zeros(n_food + 1, dtype=np.int64)
    qt = np.zeros(n_food + 1, dtype=np.int64)
    first = 0
    last = 0
    waiting = 0

    # initial foragers in patch
    
    X = np.zeros(A + 1, dtype=np.int64)
    Y = np.zeros(A + 1, dtype=np.int64)
    a = 1
    for k in range(NP):
        x0 = (k // N1) * N
        y0 = (k % N1) * N
        cells = np.random.choice(N * N, foragers_per_patch, replace=False)
        for c in cells:
            X[a] = x0 + c // N
            Y[a] = y0 + c % N
            forager[X[a], Y[a]] = a
            a += 1
        patch_cnt[k] = foragers_per_patch

    # mutant
    
    ftype = np.zeros(A + 1, dtype=np.int8)
    ftype[:] = res_type
    mutants = np.random.choice(A, n_mut, replace=False)
    for b in mutants:
        ftype[b + 1] = 1 - res_type

    travelling = np.zeros(A + 1, dtype=np.int8)
    travel_left = np.zeros(A + 1, dtype=np.int64)
    pi = np.zeros(A + 1, dtype=np.int64)
    pj = np.zeros(A + 1, dtype=np.int64)
    leave = np.zeros(A + 1, dtype=np.int8)
    clock = np.zeros(A + 1, dtype=np.int64)

    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    search_time = np.zeros(A + 1)
    travel_time = np.zeros(A + 1)

    newX = np.zeros(A + 1, dtype=np.int64)
    newY = np.zeros(A + 1, dtype=np.int64)
    usedX = np.zeros(A + 1, dtype=np.int64)
    usedY = np.zeros(A + 1, dtype=np.int64)
    order = np.zeros(A, dtype=np.int64)
    freeX = np.zeros(N * N, dtype=np.int64)
    freeY = np.zeros(N * N, dtype=np.int64)
    nbX = np.zeros(4, dtype=np.int64)
    nbY = np.zeros(4, dtype=np.int64)

    for t in range(steps):

        # food grows back
        
        while waiting > 0 and qt[first] <= t:
            x = qx[first]
            y = qy[first]
            food[x, y] = 1
            patch_food[(x // N) * N1 + (y // N)] += 1
            first = (first + 1) % len(qx)
            waiting -= 1

        # travellers land in a random neighbouring patch
        
        for a in range(1, A + 1):
            if travelling[a] == 0 or travel_left[a] > 0:
                continue
            i = pi[a]
            j = pj[a]
            start = np.random.randint(4)
            found = False
            for s in range(4):
                r = (start + s) % 4
                if r == 0:
                    x0 = ((i + 1) % N1) * N; y0 = j * N
                elif r == 1:
                    x0 = ((i - 1) % N1) * N; y0 = j * N
                elif r == 2:
                    x0 = i * N; y0 = ((j + 1) % N1) * N
                else:
                    x0 = i * N; y0 = ((j - 1) % N1) * N

                # try some random sites first
                
                for k in range(50):
                    x = np.random.randint(x0, x0 + N)
                    y = np.random.randint(y0, y0 + N)
                    if forager[x, y] == 0:
                        found = True
                        break
                if found:
                    break

                # otherwise take one of the free sites
                
                nfree = 0
                for x in range(x0, x0 + N):
                    for y in range(y0, y0 + N):
                        if forager[x, y] == 0:
                            freeX[nfree] = x
                            freeY[nfree] = y
                            nfree += 1
                if nfree > 0:
                    r = np.random.randint(nfree)
                    x = freeX[r]
                    y = freeY[r]
                    found = True
                    break

            if not found:
                continue

            travelling[a] = 0
            forager[x, y] = a
            X[a] = x
            Y[a] = y
            clock[a] = 0
            k = (x // N) * N1 + (y // N)
            patch_cnt[k] += 1
            if food[x, y] == 1:
                food[x, y] = 0
                patch_food[k] -= 1
                food_eaten[a] += 1
                clock[a] += 1
                qx[last] = x
                qy[last] = y
                qt[last] = t + regrowth_time
                last = (last + 1) % len(qx)
                waiting += 1

        # leave or stay
        
        for a in range(1, A + 1):
            leave[a] = 0
            if travelling[a] == 1:
                continue

            if ftype[a] == HEU:
                if clock[a] >= T_h:
                    leave[a] = 1
            else:
            
                # MVT: leave when the expected gain rate here is not above E*
                
                k = (X[a] // N) * N1 + (Y[a] // N)
                n = patch_food[k]
                m = patch_cnt[k]
                if n > N_MAX:
                    n = N_MAX
                if m > M_MAX:
                    m = M_MAX
                if m < 1:
                    m = 1
                if Ef * qtab[n, m] - Es <= E_star:
                    leave[a] = 1

            if leave[a] == 1:
                continue

            # pick a free neighbour site inside the patch
            
            x = X[a]
            y = Y[a]
            newX[a] = x
            newY[a] = y
            x0 = (x // N) * N
            y0 = (y // N) * N
            nbX[0] = x0 + (x - x0 + 1) % N; nbY[0] = y
            nbX[1] = x0 + (x - x0 - 1) % N; nbY[1] = y
            nbX[2] = x;                     nbY[2] = y0 + (y - y0 + 1) % N
            nbX[3] = x;                     nbY[3] = y0 + (y - y0 - 1) % N
            nfree = 0
            
            for d in range(4):
                if forager[nbX[d], nbY[d]] == 0:
                    nfree += 1
            if nfree > 0:
                r = np.random.randint(nfree)
                for d in range(4):
                    if forager[nbX[d], nbY[d]] == 0:
                        if r == 0:
                            newX[a] = nbX[d]
                            newY[a] = nbY[d]
                            break
                        r -= 1

        # random order; if two want the same site the first one gets it
        
        n_move = 0
        for a in range(1, A + 1):
            if travelling[a] == 0 and leave[a] == 0:
                order[n_move] = a
                n_move += 1
        for k in range(n_move - 1, 0, -1):
            r = np.random.randint(k + 1)
            tmp = order[k]
            order[k] = order[r]
            order[r] = tmp

        n_used = 0
        for k in range(n_move):
            a = order[k]
            if newX[a] == X[a] and newY[a] == Y[a]:
                continue
            if claimed[newX[a], newY[a]] == 0:
                claimed[newX[a], newY[a]] = 1
                usedX[n_used] = newX[a]
                usedY[n_used] = newY[a]
                n_used += 1
            else:
                newX[a] = X[a]
                newY[a] = Y[a]
        for k in range(n_used):
            claimed[usedX[k], usedY[k]] = 0

        # leavers start travelling
        
        for a in range(1, A + 1):
            if travelling[a] == 0 and leave[a] == 1:
                pi[a] = X[a] // N
                pj[a] = Y[a] // N
                forager[X[a], Y[a]] = 0
                visits[a] += 1
                patch_cnt[pi[a] * N1 + pj[a]] -= 1
                travelling[a] = 1
                travel_left[a] = tau

        # stayers move and eat
        
        for k in range(n_move):
            a = order[k]
            if newX[a] != X[a] or newY[a] != Y[a]:
                forager[X[a], Y[a]] = 0
        for k in range(n_move):
            a = order[k]
            x = newX[a]
            y = newY[a]
            forager[x, y] = a
            X[a] = x
            Y[a] = y
            search_time[a] += 1
            if food[x, y] == 1:
                food[x, y] = 0
                patch_food[(x // N) * N1 + (y // N)] -= 1
                food_eaten[a] += 1
                clock[a] += 1
                qx[last] = x
                qy[last] = y
                qt[last] = t + regrowth_time
                last = (last + 1) % len(qx)
                waiting += 1

        # travel
        
        for a in range(1, A + 1):
            if travelling[a] == 1:
                travel_left[a] -= 1
                travel_time[a] += 1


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


# realizations

@njit(cache=True)
def run_batch(Ef, Es, T_h, E_star, qtab, res_type, n_mut, dist, seed_start, n_runs):
    stats = np.zeros((n_runs, 13))
    for run in range(n_runs):
        out = simulate(Ef, Es, T_h, E_star, qtab, res_type, n_mut, dist, seed_start + run)
        res_rate = out[0, 0] / out[0, 5]
        mut_rate = out[1, 0] / out[1, 5]
        stats[run, 0] = res_rate
        stats[run, 1:6] = out[0, 1:6]
        stats[run, 6] = mut_rate
        stats[run, 7:12] = out[1, 1:6]
        stats[run, 12] = mut_rate - res_rate
    return stats


# averages for residents or mutants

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
        food_pv = np.sum(food) / np.sum(vis)
        stay_pv = np.sum(search) / np.sum(vis)
    else:
        food_pv = food_pf
        stay_pv = np.sum(search) / people
    return [np.mean(rate), np.std(rate, ddof=1),
            food_pf, visits_pf, capture_rate, food_pv, stay_pv,
            Ef * food_pv, Es * stay_pv, Et * tau, travel_frac]


#  invasion test

def invasion_test(Ef, Es, T_h, E_star, qtab, res_type):

    if res_type == MVT:
        name = heur + " invading MVT"
    else:
        name = "MVT invading " + heur

    samples = []
    decision = 0
    rounds = 0
    
    for rnd in range(max_rounds):
        rounds = rnd + 1
        seed_start = 1234 + 10000 * n_mut + batch * rnd
        samples.append(run_batch(Ef, Es, T_h, E_star, qtab, res_type, n_mut, dist, seed_start, batch))

        s = np.vstack(samples)
        delta = np.mean(s[:, 12])
        se = np.std(s[:, 12], ddof=1) / np.sqrt(len(s))
        print(f"  {name} | Ef={Ef:.3f} Es={Es:.3f} round {rounds}: "
              f"delta={delta:.5f} SE={se:.5f} (n={len(s)})", flush=True)

        if delta > 2 * se:
            decision = 1
            break
        if delta < -2 * se:
            decision = -1
            break

    s = np.vstack(samples)
    residents = group_summary(s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5], Ef, Es)
    mutants = group_summary(s[:, 6], s[:, 7], s[:, 8], s[:, 9], s[:, 10], s[:, 11], Ef, Es)
    detail = [Ef, Es, res_type, n_mut, len(s), delta, se] + residents + mutants
    rates = [np.mean(s[:, 0]), np.std(s[:, 0], ddof=1), np.mean(s[:, 6]), np.std(s[:, 6], ddof=1)]
    return decision, delta, se, rounds, detail, rates


# both invasion tests for one (Ef, Es)

def worker(task):
    Ef, Es, T_h, E_star, qtab = task
    t0 = time.time()
    print(f"START Ef={Ef:.3f} Es={Es:.3f} (m_{heur}={T_h:.0f}, E*={E_star:.4f})", flush=True)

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

    print(f"DONE Ef={Ef:.3f} Es={Es:.3f}: outcome={outcome} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    row = [Ef, Es, T_h, E_star, h_inv, m_inv, outcome, d1, se1, r1, d2, se2, r2] + rates1 + rates2
    return row, [detail1, detail2]


#  main   

if __name__ == "__main__":

    print(f"{heur} vs MVT, food {tag}: {n_mut} mutants of {A} foragers", flush=True)

    heur_table = np.loadtxt(f"FN_matrix_{tag}.txt", ndmin=2)
    mvt_table = np.loadtxt(f"MVT_matrix_{tag}.txt", ndmin=2)
    qtab = np.loadtxt("q_table.txt")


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
    header = (f"Ef Es m_{H} E_star {H}_invades_MVT MVT_invades_{H} outcome "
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
        for row, detail_rows in pool.imap_unordered(worker, tasks):
            summary.append(row)
            details.extend(detail_rows)
            done += 1
            hours = (time.time() - start) / 3600
            print(f"{done}/{len(tasks)} done, {hours:.2f} h, ETA {hours / done * (len(tasks) - done):.2f} h", flush=True)
            if done % 50 == 0:
                np.savetxt(f"Invasion_results_MVT_{H}_{tag}_partial.txt", np.array(summary), header=header)
                np.savetxt(f"Detailed_rates_MVT_{H}_{tag}_partial.txt", np.array(details), header=details_header)

    np.savetxt(f"Invasion_results_MVT_{H}_{tag}.txt", np.array(summary), header=header)
    np.savetxt(f"Detailed_rates_MVT_{H}_{tag}.txt", np.array(details), header=details_header)
    print("Done.")
