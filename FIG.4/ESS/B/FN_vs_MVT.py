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
    food_count_agent,
    time_since_last_capture,
    agent_type,
    strategy_rate,
    regrowth_time,
    F_N,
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
        # FN
        # =================================================

        if atype == 0:

            if food_count_agent[agent] >= F_N:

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

            food_count_agent[agent] = 0

            time_since_last_capture[agent] = 0

            neigh = neighbour_patches(i, j, N1, N, tau)

            r = np.random.randint(4)

            px = neigh[r, 0]
            py = neigh[r, 1]

            nx = np.random.randint(px, px + N)
            ny = np.random.randint(py, py + N)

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

            time_since_last_capture[agent] += 1

        new_forager[nx, ny] = agent

        # =================================================
        # FOOD CAPTURE
        # =================================================

        if food_sites[nx, ny] == 1 and food_present[nx, ny] == 1:

            food_present[nx, ny] = 0

            food_timer[nx, ny] = regrowth_time

            food_eaten_agent[agent] += 1

            food_count_agent[agent] += 1

            time_since_last_capture[agent] = 0

    forager[:, :] = new_forager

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
# LOAD FN DATA
# =========================================================

FN_data = np.loadtxt("FN_matrix_B.txt")

FN_dict_F = {}

for row in FN_data:

    FN_dict_F[(row[0], row[1])] = row[3]

# =========================================================
# LOAD FMVT DATA
# =========================================================

FMVT_data = np.loadtxt("FMVT_matrix_B.txt")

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
    F_N,
    FMVT_rate,
    n_FN,
    n_FMVT
):

    total_agents = n_FN + n_FMVT

    FN_results = np.zeros(n_realizations)

    FMVT_results = np.zeros(n_realizations)

    for rr in range(n_realizations):

        np.random.seed(rr + 12345)

        food_sites = np.zeros((L, L), dtype=np.int32)
        food_present = np.zeros((L, L), dtype=np.int32)

        forager = np.zeros((L, L), dtype=np.int32)

        food_timer = np.zeros((L, L), dtype=np.int32)

        food_count_agent = np.zeros(total_agents + 1, dtype=np.int32)

        time_since_last_capture = np.zeros(total_agents + 1)

        food_eaten_agent = np.zeros(total_agents + 1)

        patch_visits_agent = np.zeros(total_agents + 1)

        # =================================================
        # STRATEGIES
        # =================================================

        agent_type = np.zeros(total_agents + 1, dtype=np.int32)

        strategy_rate = np.zeros(total_agents + 1)

        for a in range(1, total_agents + 1):

            if a <= n_FN:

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

            F = np.random.binomial(N * N, p)

            #lam = N * N * p # same mean
            #F = np.random.poisson(lam)

            # mu = N * N * p
            # disp=1
            # p_nb = disp / (disp + mu)
            # F = np.random.negative_binomial(disp, p_nb)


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
                food_count_agent,
                time_since_last_capture,
                agent_type,
                strategy_rate,
                regrowth_time,
                F_N,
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

        FN_sum = 0.0
        FN_count = 0

        FMVT_sum = 0.0
        FMVT_count = 0

        for a in range(1, total_agents + 1):

            if agent_type[a] == 0:

                FN_sum += rates[a]
                FN_count += 1

            else:

                FMVT_sum += rates[a]
                FMVT_count += 1

        if FN_count > 0:

            FN_results[rr] = FN_sum / FN_count

        if FMVT_count > 0:

            FMVT_results[rr] = FMVT_sum / FMVT_count

    FN_mean = -999.0
    FMVT_mean = -999.0

    FN_std = -999.0
    FMVT_std = -999.0

    if n_FN > 0:

        FN_mean = np.mean(FN_results)
        FN_std = np.std(FN_results)

    if n_FMVT > 0:

        FMVT_mean = np.mean(FMVT_results)
        FMVT_std = np.std(FMVT_results)

    return (
        FN_mean,
        FN_std,
        FMVT_mean,
        FMVT_std
    )

# =========================================================
# FINITE-FREQUENCY INVASION ANALYSIS
# =========================================================

def invasion_direction(Ef, Es, resident_type):

    N_total = N1 * N1 * foragers_per_patch

    max_mutants = max(2, int(0.01 * N_total))

    F_N = FN_dict_F[(Ef, Es)]

    FMVT_rate = FMVT_dict_R[(Ef, Es)]

    positive_found = False
    negative_found = False
    neutral_found = False

    save_rows = []

    if resident_type == "FMVT":

        for m in range(1, max_mutants + 1):

            (
                FN_mutant_mean,
                FN_mutant_std,
                FMVT_res_mean,
                FMVT_res_std
            ) = run_single(
                Ef,
                Es,
                F_N,
                FMVT_rate,
                m,
                N_total - m
            )

            delta = FN_mutant_mean - FMVT_res_mean

            delta_std = np.sqrt(
                FN_mutant_std**2 +
                FMVT_res_std**2
            )

            print(
                f"FN invading FMVT | "
                f"Ef={Ef:.3f} "
                f"Es={Es:.3f} "
                f"m={m} "
                f"delta={delta:.6f}",
                flush=True
            )

            save_rows.append([
                Ef,
                Es,
                0,
                m,
                FN_mutant_mean,
                FN_mutant_std,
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

    else:

        for m in range(1, max_mutants + 1):

            (
                FN_res_mean,
                FN_res_std,
                FMVT_mut_mean,
                FMVT_mut_std
            ) = run_single(
                Ef,
                Es,
                F_N,
                FMVT_rate,
                N_total - m,
                m
            )

            delta = FMVT_mut_mean - FN_res_mean

            delta_std = np.sqrt(
                FN_res_std**2 +
                FMVT_mut_std**2
            )

            print(
                f"FMVT invading FN | "
                f"Ef={Ef:.3f} "
                f"Es={Es:.3f} "
                f"m={m} "
                f"delta={delta:.6f}",
                flush=True
            )

            save_rows.append([
                Ef,
                Es,
                1,
                m,
                FMVT_mut_mean,
                FMVT_mut_std,
                FN_res_mean,
                FN_res_std,
                delta,
                delta_std
            ])

            if delta > eps:

                positive_found = True

            elif delta < -eps:

                negative_found = True

            else:

                neutral_found = True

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

    FN_vs_FMVT, rows1 = invasion_direction(
        Ef,
        Es,
        resident_type="FMVT"
    )

    FMVT_vs_FN, rows2 = invasion_direction(
        Ef,
        Es,
        resident_type="FN"
    )

    if FN_vs_FMVT == -1 and FMVT_vs_FN == 1:

        outcome = 1

    elif FN_vs_FMVT == 1 and FMVT_vs_FN == -1:

        outcome = 2

    elif FN_vs_FMVT == 1 and FMVT_vs_FN == 1:

        outcome = 3

    elif FN_vs_FMVT == 0 and FMVT_vs_FN == 0:

        outcome = 4

    else:

        outcome = 5

    print(
        f"FINAL | Ef={Ef:.3f} "
        f"Es={Es:.3f} "
        f"Outcome={outcome}",
        flush=True
    )

    summary_row = [
        Ef,
        Es,
        FN_vs_FMVT,
        FMVT_vs_FN,
        outcome
    ]

    return summary_row, rows1 + rows2

# =========================================================
# WORKER
# =========================================================

def worker(params):

    Ef, Es = params

    print(
        f"START Ef={Ef:.3f} Es={Es:.3f}",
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

    param_list = list(FN_dict_F.keys())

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

    np.savetxt(
        "Invasion_results_FN_B.txt",
        all_summary,
        header=(
            "Ef Es "
            "FN_vs_FMVT "
            "FMVT_vs_FN "
            "outcome"
        )
    )

    np.savetxt(
        "Detailed_rates_FN_B.txt",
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
