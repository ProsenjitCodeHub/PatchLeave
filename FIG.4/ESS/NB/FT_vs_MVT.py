import numpy as np
from numba import njit
import multiprocessing as mp
import time

# =========================================================
# PARAMETERS
# =========================================================

N1 = 100
N = 15

tau = 100

foragers_per_patch = 3

regrowth_time = 500

p = 0.01

L = N1 * N + (N1 - 1) * tau

Et = 0.01

steps = 100000

n_realizations = 10

eps = 1e-3

# =========================================================
# PATCH POSITIONS
# =========================================================

patch_positions = np.zeros((N1 * N1, 2), dtype=np.int32)

idx = 0

for i in range(N1):

    for j in range(N1):

        patch_positions[idx, 0] = i * (N + tau)
        patch_positions[idx, 1] = j * (N + tau)

        idx += 1

# =========================================================
# PATCH NEIGHBOURS
# =========================================================

@njit
def patch_neighbours(x, y, x0, y0, N):

    neigh = np.zeros((4, 2), dtype=np.int32)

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

    return neigh

# =========================================================
# NEIGHBOUR PATCHES
# =========================================================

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

# =========================================================
# SHUFFLE
# =========================================================

@njit
def shuffle_positions(arr):

    n = arr.shape[0]

    for i in range(n - 1, 0, -1):

        j = np.random.randint(i + 1)

        tmp0 = arr[i, 0]
        tmp1 = arr[i, 1]

        arr[i, 0] = arr[j, 0]
        arr[i, 1] = arr[j, 1]

        arr[j, 0] = tmp0
        arr[j, 1] = tmp1

# =========================================================
# ONE STEP UPDATE
# =========================================================

@njit
def one_step_update(
    food_sites,
    food_present,
    forager,
    food_timer,
    time_spent,
    time_since_last_capture,
    agent_type,
    strategy_rate,
    regrowth_time,
    T_leave,
    N,
    N1,
    tau,
    food_eaten_agent,
    patch_visits_agent,
    Ef,
    Es
):

    L = forager.shape[0]

    ps = N + tau

    new_forager = np.zeros_like(forager)

    new_time = np.zeros_like(time_spent)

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

    for k in range(total_agents):

        x = positions[k, 0]
        y = positions[k, 1]

        agent = forager[x, y]

        forager[x, y] = 0

        atype = agent_type[agent]

        x0 = (x // ps) * ps
        y0 = (y // ps) * ps

        i = x0 // ps
        j = y0 // ps

        nx, ny = x, y

        leave_now = False

        # =================================================
        # FT
        # =================================================

        if atype == 0:

            if time_spent[x, y] >= T_leave:

                leave_now = True

        # =================================================
        # FMVT
        # =================================================

        else:

            dt = time_since_last_capture[agent]

            marginal_rate = 1.0 / (dt + 1.0)

            if marginal_rate <= strategy_rate[agent]:

                leave_now = True

        # =================================================
        # LEAVE PATCH
        # =================================================

        if leave_now:

            patch_visits_agent[agent] += 1

            time_since_last_capture[agent] = 0

            neigh = neighbour_patches(i, j, N1, N, tau)

            r = np.random.randint(4)

            px = neigh[r, 0]
            py = neigh[r, 1]

            nx = np.random.randint(px, px + N)
            ny = np.random.randint(py, py + N)

            new_time_val = 0

        # =================================================
        # STAY INSIDE PATCH
        # =================================================

        else:

            neigh = patch_neighbours(x, y, x0, y0, N)

            r = np.random.randint(4)

            tx = neigh[r, 0]
            ty = neigh[r, 1]

            if new_forager[tx, ty] == 0:

                nx, ny = tx, ty

            else:

                nx, ny = x, y

            new_time_val = time_spent[x, y] + 1

            time_since_last_capture[agent] += 1

        new_forager[nx, ny] = agent

        new_time[nx, ny] = new_time_val

        # =================================================
        # FOOD CAPTURE
        # =================================================

        if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:

            food_present[nx, ny] = 0

            food_timer[nx, ny] = regrowth_time

            food_eaten_agent[agent] += 1

            time_since_last_capture[agent] = 0

    forager[:, :] = new_forager

    time_spent[:, :] = new_time

    # =====================================================
    # REGROWTH
    # =====================================================

    for x in range(L):

        for y in range(L):

            if food_timer[x, y] > 0:

                food_timer[x, y] -= 1

                if food_timer[x, y] == 0:

                    food_present[x, y] = 1

# =========================================================
# LOAD FT DATA
# =========================================================

FT_data = np.loadtxt("FT_matrix_NB.txt")

FT_dict_T = {}

for row in FT_data:

    FT_dict_T[(row[0], row[1])] = row[3]

# =========================================================
# LOAD FMVT DATA
# =========================================================

FMVT_data = np.loadtxt("FMVT_matrix_NB.txt")

FMVT_dict_R = {}

for row in FMVT_data:

    FMVT_dict_R[(row[0], row[1])] = row[2]

# =========================================================
# SINGLE ECOLOGICAL RUN
# =========================================================

@njit
def run_single(
    Ef,
    Es,
    T_leave,
    FMVT_rate,
    n_FT,
    n_FMVT
):

    total_agents = n_FT + n_FMVT

    FT_results = np.zeros(n_realizations)

    FMVT_results = np.zeros(n_realizations)

    for rr in range(n_realizations):

        np.random.seed(rr + 12345)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)

        forager = np.zeros((L, L), dtype=np.int32)

        food_timer = np.zeros((L, L), dtype=np.int32)

        time_spent = np.zeros((L, L), dtype=np.int32)

        time_since_last_capture = np.zeros(total_agents + 1)

        food_eaten_agent = np.zeros(total_agents + 1)

        patch_visits_agent = np.zeros(total_agents + 1)

        # =================================================
        # STRATEGIES
        # =================================================

        agent_type = np.zeros(total_agents + 1, dtype=np.int32)

        strategy_rate = np.zeros(total_agents + 1)

        for a in range(1, total_agents + 1):

            if a <= n_FT:

                agent_type[a] = 0

            else:

                agent_type[a] = 1

                strategy_rate[a] = FMVT_rate

        # =================================================
        # FOOD INITIALIZATION
        # =================================================

        for k in range(patch_positions.shape[0]):

            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            #F = np.random.binomial(N * N, p)

            #lam = N * N * p # same mean
            #F = np.random.poisson(lam)

            mu = N * N * p
            disp=1
            p_nb = disp / (disp + mu)
            F = np.random.negative_binomial(disp, p_nb)


            F = min(F, N*N)



            coords = np.empty((N * N, 2), dtype=np.int32)

            idx2 = 0

            for x in range(x0, x0 + N):

                for y in range(y0, y0 + N):

                    coords[idx2, 0] = x
                    coords[idx2, 1] = y

                    idx2 += 1

            if F > 0:

                chosen_idx = np.random.choice(
                    coords.shape[0],
                    F,
                    replace=False
                )

                for ii in chosen_idx:

                    x = coords[ii, 0]
                    y = coords[ii, 1]

                    food_sites[x, y] = 1
                    food_present[x, y] = 1

        # =================================================
        # RANDOM INITIALIZATION
        # =================================================

        coords = np.empty((N1 * N1 * N * N, 2), dtype=np.int32)

        idx = 0

        for k in range(patch_positions.shape[0]):

            x0 = patch_positions[k, 0]
            y0 = patch_positions[k, 1]

            for x in range(x0, x0 + N):

                for y in range(y0, y0 + N):

                    coords[idx, 0] = x
                    coords[idx, 1] = y

                    idx += 1

        shuffle_positions(coords)

        for a in range(1, total_agents + 1):

            x = coords[a - 1, 0]
            y = coords[a - 1, 1]

            forager[x, y] = a

        # =================================================
        # DYNAMICS
        # =================================================

        for t in range(steps):

            one_step_update(
                food_sites,
                food_present,
                forager,
                food_timer,
                time_spent,
                time_since_last_capture,
                agent_type,
                strategy_rate,
                regrowth_time,
                T_leave,
                N,
                N1,
                tau,
                food_eaten_agent,
                patch_visits_agent,
                Ef,
                Es
            )

        # =================================================
        # FITNESS
        # =================================================

        rates = (
            food_eaten_agent * Ef
            - Es * steps
            - Et * tau * patch_visits_agent
        ) / (
            steps + tau * patch_visits_agent
        )

        FT_sum = 0.0
        FT_count = 0

        FMVT_sum = 0.0
        FMVT_count = 0

        for a in range(1, total_agents + 1):

            if agent_type[a] == 0:

                FT_sum += rates[a]
                FT_count += 1

            else:

                FMVT_sum += rates[a]
                FMVT_count += 1

        if FT_count > 0:

            FT_results[rr] = FT_sum / FT_count

        if FMVT_count > 0:

            FMVT_results[rr] = FMVT_sum / FMVT_count

    FT_mean = -999.0
    FMVT_mean = -999.0

    FT_std = -999.0
    FMVT_std = -999.0

    if n_FT > 0:

        FT_mean = np.mean(FT_results)
        FT_std = np.std(FT_results)

    if n_FMVT > 0:

        FMVT_mean = np.mean(FMVT_results)
        FMVT_std = np.std(FMVT_results)

    return (
        FT_mean,
        FT_std,
        FMVT_mean,
        FMVT_std
    )

# =========================================================
# FINITE-FREQUENCY INVASION ANALYSIS
# =========================================================

def invasion_direction(Ef, Es, resident_type):

    N_total = N1 * N1 * foragers_per_patch

    max_mutants = max(2, int(0.01 * N_total))

    T_leave = FT_dict_T[(Ef, Es)]

    FMVT_rate = FMVT_dict_R[(Ef, Es)]

    positive_found = False
    negative_found = False
    neutral_found = False

    save_rows = []

    # =====================================================
    # FT invading FMVT
    # =====================================================

    if resident_type == "FMVT":

        for m in range(1, max_mutants + 1):

            (
                FT_mutant_mean,
                FT_mutant_std,
                FMVT_res_mean,
                FMVT_res_std
            ) = run_single(
                Ef,
                Es,
                T_leave,
                FMVT_rate,
                m,
                N_total - m
            )

            delta = FT_mutant_mean - FMVT_res_mean

            delta_std = np.sqrt(
                FT_mutant_std**2 +
                FMVT_res_std**2
            )

            print("\n----------------------------------------")

            print(
                f"Resident = FMVT | "
                f"Ef = {Ef:.3f} | "
                f"Es = {Es:.3f}"
            )

            print(
                f"Mutants = FT | "
                f"m = {m}/{N_total} "
                f"({100*m/N_total:.2f}%)"
            )

            print(
                f"FT mutant mean  = {FT_mutant_mean:.6f}"
            )

            print(
                f"FT mutant std   = {FT_mutant_std:.6f}"
            )

            print(
                f"FMVT resident mean = {FMVT_res_mean:.6f}"
            )

            print(
                f"FMVT resident std  = {FMVT_res_std:.6f}"
            )

            print(
                f"Delta = {delta:.6f} ± {delta_std:.6f}"
            )

            print(
                "----------------------------------------",
                flush=True
            )

            save_rows.append([
                Ef,
                Es,
                0,
                m,
                FT_mutant_mean,
                FT_mutant_std,
                FMVT_res_mean,
                FMVT_res_std,
                delta,
                delta_std
            ])

            if delta > eps:

                positive_found = True

            elif delta < -eps:

                negative_found = True

            else:

                neutral_found = True

    # =====================================================
    # FMVT invading FT
    # =====================================================

    else:

        for m in range(1, max_mutants + 1):

            (
                FT_res_mean,
                FT_res_std,
                FMVT_mut_mean,
                FMVT_mut_std
            ) = run_single(
                Ef,
                Es,
                T_leave,
                FMVT_rate,
                N_total - m,
                m
            )

            delta = FMVT_mut_mean - FT_res_mean

            delta_std = np.sqrt(
                FT_res_std**2 +
                FMVT_mut_std**2
            )

            print("\n----------------------------------------")

            print(
                f"Resident = FT | "
                f"Ef = {Ef:.3f} | "
                f"Es = {Es:.3f}"
            )

            print(
                f"Mutants = FMVT | "
                f"m = {m}/{N_total} "
                f"({100*m/N_total:.2f}%)"
            )

            print(
                f"FMVT mutant mean = {FMVT_mut_mean:.6f}"
            )

            print(
                f"FMVT mutant std  = {FMVT_mut_std:.6f}"
            )

            print(
                f"FT resident mean = {FT_res_mean:.6f}"
            )

            print(
                f"FT resident std  = {FT_res_std:.6f}"
            )

            print(
                f"Delta = {delta:.6f} ± {delta_std:.6f}"
            )

            print(
                "----------------------------------------",
                flush=True
            )

            save_rows.append([
                Ef,
                Es,
                1,
                m,
                FMVT_mut_mean,
                FMVT_mut_std,
                FT_res_mean,
                FT_res_std,
                delta,
                delta_std
            ])

            if delta > eps:

                positive_found = True

            elif delta < -eps:

                negative_found = True

            else:

                neutral_found = True

    # =====================================================
    # FINAL CLASSIFICATION
    # =====================================================

    if negative_found and not positive_found:

        status = -1

    elif positive_found and not negative_found:

        status = 1

    elif neutral_found and not positive_found and not negative_found:

        status = 0

    else:

        status = 2

    return status, save_rows

# =========================================================
# GLOBAL INVASION TEST
# =========================================================

def invasion_test(Ef, Es):

    FT_vs_FMVT, rows1 = invasion_direction(
        Ef,
        Es,
        resident_type="FMVT"
    )

    FMVT_vs_FT, rows2 = invasion_direction(
        Ef,
        Es,
        resident_type="FT"
    )

    # =====================================================
    # ECOLOGICAL CLASSIFICATION
    # =====================================================

    if FT_vs_FMVT == -1 and FMVT_vs_FT == 1:

        outcome = 1

    elif FT_vs_FMVT == 1 and FMVT_vs_FT == -1:

        outcome = 2

    elif FT_vs_FMVT == 1 and FMVT_vs_FT == 1:

        outcome = 3

    elif FT_vs_FMVT == 0 and FMVT_vs_FT == 0:

        outcome = 4

    else:

        outcome = 5

    print("\n========================================")

    print(
        f"FINAL RESULT | "
        f"Ef={Ef:.3f} Es={Es:.3f}"
    )

    print(
        f"FT_vs_FMVT = {FT_vs_FMVT}"
    )

    print(
        f"FMVT_vs_FT = {FMVT_vs_FT}"
    )

    print(
        f"OUTCOME = {outcome}"
    )

    print(
        "========================================\n",
        flush=True
    )

    summary_row = [
        Ef,
        Es,
        FT_vs_FMVT,
        FMVT_vs_FT,
        outcome
    ]

    return summary_row, rows1 + rows2

# =========================================================
# WORKER
# =========================================================

def worker(params):

    Ef, Es = params

    print(
        f"\nSTART Ef={Ef:.3f} Es={Es:.3f}",
        flush=True
    )

    t0 = time.time()

    summary, detailed_rows = invasion_test(Ef, Es)

    t1 = time.time()

    print(
        f"DONE Ef={Ef:.3f} Es={Es:.3f} "
        f"time={(t1-t0)/60:.2f} mins",
        flush=True
    )

    return summary, detailed_rows

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    param_list = list(FT_dict_T.keys())

    start_total = time.time()

    all_summary = []

    all_details = []

    with mp.Pool(32) as pool:

        outputs = pool.map(worker, param_list)

    for summary, details in outputs:

        all_summary.append(summary)

        for row in details:

            all_details.append(row)

    all_summary = np.array(all_summary)

    all_details = np.array(all_details)

    # =====================================================
    # SAVE SUMMARY
    # =====================================================

    np.savetxt(
        "Invasion_results_FT_NB.txt",
        all_summary,
        header=(
            "Ef Es "
            "FT_vs_FMVT "
            "FMVT_vs_FT "
            "outcome"
        )
    )

    # =====================================================
    # SAVE DETAILED RATES
    # =====================================================

    np.savetxt(
        "Detailed_rates_FT_NB.txt",
        all_details,
        header=(
            "Ef Es resident_type m "
            "mutant_mean mutant_std "
            "resident_mean resident_std "
            "delta_mean delta_std"
        )
    )

    end_total = time.time()

    print(
        "\nTOTAL TIME (mins):",
        (end_total - start_total)/60
    )
