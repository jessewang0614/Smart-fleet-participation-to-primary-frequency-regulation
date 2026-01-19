import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.interpolate import interp1d
from src.data_loader import load_grid_data, load_obc_data

def run_q5_q7_analysis(output_dir='images'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load Data
    f_dev = load_grid_data() # Hz deviation
    obc_df = load_obc_data()

    # Grid Parameters
    y_red = np.clip(5.0 * f_dev, -1.0, 1.0)
    P_MAX = 7.0
    FCR_GAIN = 1.1
    P_BID_CAR = P_MAX / FCR_GAIN

    # OBC Interpolation Function
    xp = obc_df['Power_kW'].values
    fp = obc_df['Efficiency'].values
    # Handle P=0 -> Efficiency=0 or constant? Usually 0 power -> 0 loss, but efficiency undefined.
    # We care about Loss. Loss = P * (1 - eta).
    # If P=0, Loss=0.
    # We will interpolate Efficiency. For P very small, efficiency drops.
    eff_func = lambda p: np.interp(p, xp, fp, left=0.0, right=fp.max())

    # Find P_opt (Max Efficiency Power)
    p_scan = np.linspace(0.1, P_MAX, 1000) # Start from 0.1 to avoid 0
    e_scan = eff_func(p_scan)
    idx_max = np.argmax(e_scan)
    P_OPT = p_scan[idx_max]
    ETA_MAX = e_scan[idx_max]

    def calc_loss(p_vals):
        eff_vals = eff_func(np.abs(p_vals))
        safe_eff = np.maximum(eff_vals, 1e-6)

        loss_arr = np.zeros_like(p_vals)
        mask_ch = p_vals >= 0
        mask_dis = ~mask_ch

        loss_arr[mask_ch] = p_vals[mask_ch] * (1.0 - eff_vals[mask_ch])
        loss_arr[mask_dis] = np.abs(p_vals[mask_dis]) * (1.0 / safe_eff[mask_dis] - 1.0)
        return loss_arr

    # --- Q5: Uniform Strategy Efficiency ---
    # Each car follows full profile scaled (signed).
    p_req_uniform = P_BID_CAR * y_red
    loss_uniform = calc_loss(p_req_uniform)
    total_energy_uniform = np.sum(np.abs(p_req_uniform))
    total_loss_uniform = np.sum(loss_uniform)

    eta_uniform = 1.0 - (total_loss_uniform / total_energy_uniform)

    # --- Q6: Smart Strategy Limit ---
    # Limit N -> inf: Efficiency -> Eta_max (assuming we can always run at P_opt)
    eta_smart_inf = ETA_MAX

    # Calculate N0 for 90% benefit
    # Benefit range: Eta_uniform to Eta_smart_inf
    target_eta = eta_uniform + 0.9 * (eta_smart_inf - eta_uniform)

    n_values = list(range(1, 301))
    eta_smart_n = []

    p_req_total_pu = y_red

    for N in n_values:
        p_bid_total = N * P_BID_CAR
        p_req_total = p_bid_total * p_req_total_pu
        p_abs_total = np.abs(p_req_total)

        k_full = np.floor(p_abs_total / P_OPT)
        k_full = np.minimum(k_full, N)
        p_rem = p_abs_total - k_full * P_OPT

        mask_low = p_abs_total <= (N * P_OPT)
        sign = np.sign(p_req_total)

        p_opt_signed = sign * P_OPT
        loss_opt = calc_loss(p_opt_signed)

        p_rem_signed = sign * p_rem
        loss_rem = calc_loss(p_rem_signed)

        p_high_avg = p_req_total / N
        loss_high = calc_loss(p_high_avg) * N

        total_loss_t = np.zeros_like(p_req_total)
        total_loss_t[mask_low] = k_full[mask_low] * loss_opt[mask_low] + loss_rem[mask_low]
        total_loss_t[~mask_low] = loss_high[~mask_low]

        eta_n = 1.0 - (np.sum(total_loss_t) / np.sum(p_abs_total))
        eta_smart_n.append(eta_n)

    n0_q6 = next((n for n, e in zip(n_values, eta_smart_n) if e >= target_eta), None)

    plt.figure(figsize=(10, 6))
    plt.plot(n_values, eta_smart_n, marker='o', label='Smart Efficiency')
    plt.axhline(eta_uniform, color='r', linestyle='--', label='Uniform Baseline')
    plt.axhline(eta_smart_inf, color='g', linestyle='--', label='Theoretical Limit')
    plt.axhline(target_eta, color='orange', linestyle=':', label='90% Target')
    plt.xscale('log')
    plt.xlabel('Fleet Size (N)')
    plt.ylabel('Efficiency')
    plt.title('Q6: Smart Strategy Efficiency Convergence')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.savefig(os.path.join(output_dir, "q6_efficiency_convergence.png"))
    plt.close()

    # --- Q7: OBC Operating Time ---
    # t_op_uniform = Fraction of time |y_red| > 0.
    t_op_uniform = np.mean(np.abs(y_red) > 1e-4) # Almost 1.0

    # t_op_smart_limit
    # Formula derived: u = (P_BID / P_MAX) * E[|y_red|]
    E_y_abs = np.mean(np.abs(y_red))
    t_op_smart_inf = (P_BID_CAR / P_MAX) * E_y_abs

    # Numerical check for finite N
    # Average Run Time = Sum(Active Cars per step) / (N * Total Steps)
    # = Mean(Active Cars) / N

    t_op_n = []

    for N in n_values:
        p_req_abs = np.abs(N * P_BID_CAR * y_red)
        n_active = np.ceil(p_req_abs / P_MAX)
        n_active = np.minimum(n_active, N)
        avg_active = np.mean(n_active)
        t_op_n.append(avg_active / N)

    # Target for Q7 (90% reduction benefit)
    # Reduction = t_uniform - t_smart
    # Target T = t_uniform - 0.9 * (t_uniform - t_smart_inf)

    target_t_op = t_op_uniform - 0.9 * (t_op_uniform - t_op_smart_inf)

    n0_q7 = next((n for n, t in zip(n_values, t_op_n) if t <= target_t_op), None)

    return {
        'q5_eta_uniform': eta_uniform,
        'q6_eta_limit': eta_smart_inf,
        'q6_n0': n0_q6,
        'q6_p_opt': P_OPT,
        'q7_t_op_uniform': t_op_uniform,
        'q7_t_op_limit': t_op_smart_inf,
        'q7_n0': n0_q7
    }

if __name__ == "__main__":
    print(run_q5_q7_analysis())
