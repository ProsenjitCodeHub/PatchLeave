#======================  MVT (expected marginal rate) with explicit travel time:  ======================
#======================  self-consistent habitat-average energy gain rate E*      ======================

import numpy as np
from numba import njit
import multiprocessing as mp
import time

# ===== PARAMETERS =====

N1 = 100
N = 15
tau = 100
foragers_per_patch = 3
regrowth_time = 500
steps = 100000
p = 0.01

Et = 0.01
n_realizations = 10

L = N1 * N
NP = N1 * N1
A = NP * foragers_per_patch

EPS = 1e-3 
MAX_ITER = 50

N_MAX = N * N
M_MAX = 20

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
def choose_destination(forager, i, j):

    start = np.random.randint(4)
    for s in range(4):
        px, py = neighbour_patch_origin(i, j, (start + s) % 4)
        for _ in range(50):                            # fast path
            x = np.random.randint(px, px + N)
            y = np.random.randint(py, py + N)
            if forager[x, y] == 0:
                return x, y
        cnt = 0 
        for x in range(px, px + N):
            for y in range(py, py + N):
                if forager[x, y] == 0:
                    cnt += 1
        if cnt > 0:
            r = np.random.randint(cnt)
            for x in range(px, px + N):
                for y in range(py, py + N):
                    if forager[x, y] == 0:
                        if r == 0:
                            return x, y
                        r -= 1
    return -1, -1



@njit(cache=True)
def build_q_table(n0_list, reps, max_steps, seed):

    np.random.seed(seed)
    caps = np.zeros((N_MAX + 1, M_MAX + 1))
    cnt = np.zeros((N_MAX + 1, M_MAX + 1))
    food = np.zeros((N, N), dtype=np.int8)
    occ = np.zeros((N, N), dtype=np.int32)
    claimed = np.zeros((N, N), dtype=np.int8)
    px = np.empty(M_MAX + 1, dtype=np.int32)
    py = np.empty(M_MAX + 1, dtype=np.int32)
    tx = np.empty(M_MAX + 1, dtype=np.int32)
    ty = np.empty(M_MAX + 1, dtype=np.int32)
    order = np.empty(M_MAX, dtype=np.int32)
    tchx = np.empty(M_MAX, dtype=np.int32)
    tchy = np.empty(M_MAX, dtype=np.int32)

    for m in range(1, M_MAX + 1):
        for i0 in range(n0_list.shape[0]):
            n0 = n0_list[i0]
            if n0 > N_MAX or n0 + m > N * N:
                continue
            for rep in range(reps):
                food[:, :] = 0
                occ[:, :] = 0
                cells = np.random.choice(N * N, n0, replace=False)
                for c in cells:
                    food[c // N, c % N] = 1
                cells2 = np.random.choice(N * N, m, replace=False)
                for k in range(m):
                    a = k + 1
                    px[a] = cells2[k] // N
                    py[a] = cells2[k] % N
                    occ[px[a], py[a]] = a
                n = n0
                for s in range(max_steps):
                    if n == 0:
                        break
                    for a in range(1, m + 1):
                        x = px[a]; y = py[a]
                        tx[a] = x; ty[a] = y
                        n0x = (x + 1) % N; n0y = y
                        n1x = (x - 1) % N; n1y = y
                        n2x = x;           n2y = (y + 1) % N
                        n3x = x;           n3y = (y - 1) % N
                        e0 = 1 if occ[n0x, n0y] == 0 else 0
                        e1 = 1 if occ[n1x, n1y] == 0 else 0
                        e2 = 1 if occ[n2x, n2y] == 0 else 0
                        e3 = 1 if occ[n3x, n3y] == 0 else 0
                        ne = e0 + e1 + e2 + e3
                        if ne > 0:
                            r = np.random.randint(ne)
                            done = False
                            if e0 == 1:
                                if r == 0:
                                    tx[a] = n0x; ty[a] = n0y; done = True
                                else:
                                    r -= 1
                            if (not done) and e1 == 1:
                                if r == 0:
                                    tx[a] = n1x; ty[a] = n1y; done = True
                                else:
                                    r -= 1
                            if (not done) and e2 == 1:
                                if r == 0:
                                    tx[a] = n2x; ty[a] = n2y; done = True
                                else:
                                    r -= 1
                            if (not done) and e3 == 1:
                                tx[a] = n3x; ty[a] = n3y
                    for k in range(m):
                        order[k] = k + 1
                    for k in range(m - 1, 0, -1):
                        r = np.random.randint(k + 1)
                        tmp = order[k]; order[k] = order[r]; order[r] = tmp
                    nt = 0
                    for k in range(m):
                        a = order[k]
                        if tx[a] == px[a] and ty[a] == py[a]:
                            continue
                        if claimed[tx[a], ty[a]] == 0:
                            claimed[tx[a], ty[a]] = 1
                            tchx[nt] = tx[a]; tchy[nt] = ty[a]; nt += 1
                        else:
                            tx[a] = px[a]; ty[a] = py[a]
                    for k in range(nt):
                        claimed[tchx[k], tchy[k]] = 0
                    for a in range(1, m + 1):
                        if tx[a] != px[a] or ty[a] != py[a]:
                            occ[px[a], py[a]] = 0
                    c_step = 0
                    for a in range(1, m + 1):
                        px[a] = tx[a]; py[a] = ty[a]
                        occ[px[a], py[a]] = a
                        if food[px[a], py[a]] == 1:
                            food[px[a], py[a]] = 0
                            c_step += 1
                    caps[n, m] += c_step
                    cnt[n, m] += m
                    n -= c_step

    q = np.zeros((N_MAX + 1, M_MAX + 1))
    for n in range(N_MAX + 1):
        for m in range(1, M_MAX + 1):
            if cnt[n, m] > 0:
                q[n, m] = caps[n, m] / cnt[n, m]
    return q, cnt


@njit(cache=True)
def fill_q_table(q, cnt, min_count):

    for m in range(1, M_MAX + 1):
        q[0, m] = 0.0
        last_n = -1
        for n in range(1, N_MAX + 1):
            if cnt[n, m] >= min_count:
                last_n = n
            elif last_n > 0:
                q[n, m] = min(1.0, q[last_n, m] * n / last_n)
            else:
                q[n, m] = n / (N * N)
    for n in range(N_MAX + 1):
        q[n, 0] = q[n, 1]
    return q


# =========================================================
# ONE REALIZATION (homogeneous population)
# =========================================================

@njit(cache=True)
def simulate_one(mode, E_thr, Ef, Es, qtab, seed):

    np.random.seed(seed)

    food_present = np.zeros((L, L), dtype=np.int8)
    forager = np.zeros((L, L), dtype=np.int32)
    claimed = np.zeros((L, L), dtype=np.int8)
    patch_food = np.zeros(NP, dtype=np.int32)
    patch_cnt = np.zeros(NP, dtype=np.int32)

    # food (negative binomial)
    
    mu = N * N * p
    disp = 1
    p_nb = disp / (disp + mu)
    n_food_total = 0
    for k in range(NP):
        x0 = patch_positions[k, 0]
        y0 = patch_positions[k, 1]
        #F = np.random.binomial(N*N, p)
        F = np.random.poisson(mu)
        #F = np.random.negative_binomial(disp, p_nb)
        if F > N * N:
            F = N * N
        if F > 0:
            chosen = np.random.choice(N * N, F, replace=False)
            for c in chosen:
                food_present[x0 + c // N, y0 + c % N] = 1
            n_food_total += F
            patch_food[k] = F

    cap = n_food_total + 1
    qx = np.empty(cap, dtype=np.int32)
    qy = np.empty(cap, dtype=np.int32)
    qt = np.empty(cap, dtype=np.int64)
    head = 0
    tail = 0
    qsize = 0

    # ---------- agents ----------
    
    ax = np.empty(A + 1, dtype=np.int32)
    ay = np.empty(A + 1, dtype=np.int32)
    a = 1
    for k in range(NP):
        x0 = patch_positions[k, 0]
        y0 = patch_positions[k, 1]
        chosen = np.random.choice(N * N, foragers_per_patch, replace=False)
        for c in chosen:
            x = x0 + c // N
            y = y0 + c % N
            forager[x, y] = a
            ax[a] = x
            ay[a] = y
            a += 1
        patch_cnt[k] = foragers_per_patch

    travelling = np.zeros(A + 1, dtype=np.int8)
    travel_left = np.zeros(A + 1, dtype=np.int64)
    origin_i = np.zeros(A + 1, dtype=np.int32)
    origin_j = np.zeros(A + 1, dtype=np.int32)

    food_eaten = np.zeros(A + 1)
    visits = np.zeros(A + 1)
    patch_time = np.zeros(A + 1)
    travel_time = np.zeros(A + 1)
    visit_E = np.zeros(A + 1)
    visit_t = np.zeros(A + 1)
    
    tx_arr = np.empty(A + 1, dtype=np.int32)
    ty_arr = np.empty(A + 1, dtype=np.int32)
    leave = np.zeros(A + 1, dtype=np.int8)
    touched_x = np.empty(A + 1, dtype=np.int32)
    touched_y = np.empty(A + 1, dtype=np.int32)
    units = np.empty(A, dtype=np.int64)

    for t in range(steps):

        # ---------- food regrowth ----------
        
        while qsize > 0 and qt[head] <= t:
            fx = qx[head]
            fy = qy[head]
            food_present[fx, fy] = 1
            patch_food[(fx // N) * N1 + (fy // N)] += 1
            head = (head + 1) % cap
            qsize -= 1

        # ---------- arrivals ----------
        
        for a in range(1, A + 1):
            if travelling[a] == 1 and travel_left[a] <= 0:
                x, y = choose_destination(forager, origin_i[a], origin_j[a])
                if x >= 0:
                    travelling[a] = 0
                    forager[x, y] = a
                    ax[a] = x
                    ay[a] = y
                    pk = (x // N) * N1 + (y // N)
                    patch_cnt[pk] += 1
                    if food_present[x, y] == 1:
                        food_present[x, y] = 0
                        patch_food[pk] -= 1
                        food_eaten[a] += 1
                        visit_E[a] += Ef
                        qx[tail] = x
                        qy[tail] = y
                        qt[tail] = t + regrowth_time
                        tail = (tail + 1) % cap
                        qsize += 1


        # ---------- decisions and within-patch ----------
        
        for a in range(1, A + 1):
            leave[a] = 0
            if travelling[a] == 1:
                continue
            x = ax[a]
            y = ay[a]
            i = x // N
            j = y // N
            pk = i * N1 + j
            n = patch_food[pk]
            m = patch_cnt[pk]
            if n > N_MAX:
                n = N_MAX
            if m > M_MAX:
                m = M_MAX
            if m < 1:
                m = 1
            dE = Ef * qtab[n, m] - Es                    # expected marginal energy gain rate
            if mode == 1:
                lv = dE <= E_thr                         # MVT rule
            else:
                avgE = (visit_E[a] - Et * tau) / (visit_t[a] + tau)
                lv = dE <= avgE                          # Bettinger-Grote rule
            if lv:
                leave[a] = 1
                continue

            tx_arr[a] = x
            ty_arr[a] = y
            x0 = i * N
            y0 = j * N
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

        # ---------- resolve conflicts among searching foragers ----------
        
        nu = 0
        for a in range(1, A + 1):
            if travelling[a] == 0 and leave[a] == 0:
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
            else:
                tx_arr[a] = x
                ty_arr[a] = y
        for k in range(nt):
            claimed[touched_x[k], touched_y[k]] = 0

        # ---------- departures and moves ----------
        
        for a in range(1, A + 1):
            if travelling[a] == 0 and leave[a] == 1:
                origin_i[a] = ax[a] // N
                origin_j[a] = ay[a] // N
                patch_cnt[origin_i[a] * N1 + origin_j[a]] -= 1
                forager[ax[a], ay[a]] = 0
                visits[a] += 1
                travelling[a] = 1
                travel_left[a] = tau
                visit_E[a] = 0.0
                visit_t[a] = 0.0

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
            patch_time[a] += 1
            visit_t[a] += 1
            visit_E[a] -= Es
            if food_present[x, y] == 1:
                food_present[x, y] = 0
                patch_food[(x // N) * N1 + (y // N)] -= 1
                food_eaten[a] += 1
                visit_E[a] += Ef
                qx[tail] = x
                qy[tail] = y
                qt[tail] = t + regrowth_time
                tail = (tail + 1) % cap
                qsize += 1


        
        for a in range(1, A + 1):
            if travelling[a] == 1:
                travel_left[a] -= 1
                travel_time[a] += 1


    rates = (food_eaten[1:] * Ef - Es * patch_time[1:] - Et * travel_time[1:]) / steps

    return (np.mean(rates), np.sum(food_eaten[1:]), np.sum(visits[1:]),
            np.sum(patch_time[1:]), np.sum(travel_time[1:]))


# ============ realizations ===============

@njit(cache=True)
def run_realizations(mode, E_thr, Ef, Es, qtab):

    rates = np.zeros(n_realizations)
    food = 0.0
    vis = 0.0
    ptime = 0.0
    ttime = 0.0
    for run in range(n_realizations):
        r, f, v, pt, tt = simulate_one(mode, E_thr, Ef, Es, qtab, run + 1234)
        rates[run] = r
        food += f
        vis += v
        ptime += pt
        ttime += tt
    mean_rate = np.mean(rates)
    var = 0.0
    for run in range(n_realizations):
        var += (rates[run] - mean_rate) ** 2
    std_rate = np.sqrt(var / (n_realizations - 1))
    return mean_rate, std_rate, food, vis, ptime, ttime


def summary_columns(res, Ef, Es):

    rate, rate_std, food_tot, visits_tot, ptime_tot, ttime_tot = res
    n_tot = A * n_realizations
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
    return [food_pf, visits_pf, capture_rate, food_pv, stay_pv,
            Ef * food_pv, Es * stay_pv, Et * tau, travel_frac]


# ===== SELF-CONSISTENT HABITAT-AVERAGE RATE FOR (Ef, Es) =====

def worker(params):
    Ef, Es, qtab = params
    t_start = time.time()
    print(f"START Ef={Ef:.3f}, Es={Es:.3f}", flush=True)

    # Step 1: Bettinger-Grote rule -> E_0
    res0 = run_realizations(0, 0.0, Ef, Es, qtab)
    E0 = res0[0]
    print(f"  Ef={Ef:.3f}, Es={Es:.3f}: E_0 = {E0:.5f} (Bettinger-Grote)", flush=True)

    # Steps 2, 3, ...: MVT with threshold E_{k-1} -> E_k (damped update)
    E_thr = E0
    converged = 0
    n_iter = 0
    res = res0
    for k in range(1, MAX_ITER + 1):
        res = run_realizations(1, E_thr, Ef, Es, qtab)
        E_new = res[0]
        diff = abs(E_new - E_thr)
        print(f"  Ef={Ef:.3f}, Es={Es:.3f}: iter {k}: threshold {E_thr:.5f} "
              f"-> rate {E_new:.5f} (|diff| = {diff:.2e})", flush=True)
        n_iter = k
        if diff < EPS:
            converged = 1
            E_thr = E_new
            break
        E_thr = 0.5 * (E_thr + E_new)

    if not converged:
        print(f"WARNING: no convergence for Ef={Ef:.3f}, Es={Es:.3f}", flush=True)

    print(f"DONE Ef={Ef:.3f}, Es={Es:.3f}: E* = {E_thr:.5f} "
          f"({(time.time()-t_start)/60:.1f} min)", flush=True)

    return [Ef, Es, Ef / Es, E0, E_thr, res[1], n_iter, converged] + summary_columns(res, Ef, Es)


# =========== MAIN ============

if __name__ == "__main__":


    t0 = time.time()
    n0_list = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60,
                        80, 100, 130, 160, 200])
    q, cnt = build_q_table(n0_list, 100, 50000, 999)
    qtab = fill_q_table(q, cnt, 200)
    np.savetxt("q_table.txt", qtab,
               header="rows: n = 0..N_MAX food items, columns: m = 0..M_MAX foragers")
               
    print(f"q-table built in {time.time()-t0:.1f} s", flush=True)


    Ef_values = np.logspace(np.log10(0.1), np.log10(20), 50)
    Es_values = np.logspace(np.log10(0.1), np.log10(1), 50)

    param_list = [(Ef, Es, qtab) for Ef in Ef_values for Es in Es_values]
    #param_list = [(1.414, 0.1, qtab), (5.318, 0.1, qtab), (20.0, 0.1, qtab)]   # quick test

    header = ("Ef Es Ef_over_Es E0 E_star Rate_std N_iter Converged "
              "Food_per_forager Visits_per_forager Capture_rate_per_search_step "
              "Food_per_visit Stay_per_visit Gain_per_visit "
              "Search_cost_per_visit Travel_cost_per_visit Travel_fraction")

    n_total = len(param_list)
    start = time.time()
    results = []

    with mp.Pool(32) as pool:
        for k, row in enumerate(pool.imap_unordered(worker, param_list), 1):
            results.append(row)
            elapsed = time.time() - start
            eta = elapsed / k * (n_total - k)
            print(f"=== {k}/{n_total} done ({100*k/n_total:.1f}%), "
                  f"elapsed {elapsed/3600:.2f} h, ETA {eta/3600:.2f} h ===", flush=True)
            if k % 50 == 0:
                np.savetxt("MVT_matrix_P_partial.txt", np.array(results), header=header)

    np.savetxt("MVT_matrix_P.txt", np.array(results), header=header)
    print("Done.")

    
