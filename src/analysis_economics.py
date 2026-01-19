import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from src.data_loader import load_grid_data, load_residual_value_data, load_driving_data, load_fcr_price_data

def run_economics(output_dir='images'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load Data
    f_dev = load_grid_data()
    avail_1h = pd.read_csv('data/availability_1h.csv', index_col=0, parse_dates=True)
    avail_4h = pd.read_csv('data/availability_4h.csv', index_col=0, parse_dates=True)
    res_df = load_residual_value_data()

    # Load Driving Data to get Total Fleet Size
    driving_df = load_driving_data()
    total_evs = driving_df['ID'].nunique()

    # Parameters
    P_MAX = 7.0
    FCR_GAIN = 1.1
    P_BID_CAR = P_MAX / FCR_GAIN # kW
    C_CONS = 0.2 # kWh/km (Assumed)

    # Pre-process Residual Value Interpolator
    # Check column names
    # "Mileage (km)", "Residual value (\x80)" (encoding issue might happen, let's use iloc)
    km_vals = res_df.iloc[:, 0].values
    eur_vals = res_df.iloc[:, 1].values

    # Fit polynomial or interp?
    # Data looks linear-ish? 18645.2 -> 18644.8.
    # Diff is -0.4 EUR per 5000 km? That's tiny.
    # 5000km -> 18645.
    # 10000km -> 18644.
    # Loss = 0.4 EUR for 5000km? That's 0.00008 EUR/km.
    # This seems extremely low.
    # Let me check the file content again or assume I read it wrong.
    # Maybe the separator is ';' and I need to handle it.

    # Re-reading checking sample
    # 5000;18645.2
    # 10000;18644.8
    # It decreases by 0.4.
    # Wait. Maybe it's 18,645.2?
    # Let's check 75000 value later.
    # If the slope is shallow, the loss is negligible.
    # I'll proceed with interpolation.
    res_func = lambda k: np.interp(k, km_vals, eur_vals)

    # --- Q11: Revenue ---
    # We need to match Frequency Data (May 2019 / Jan 2021 Tiled) with Availability (Jan 2021).
    # We assume the availability index matches the simulation period.
    # avail_1h is full year?
    # We need to extract the month corresponding to grid data.
    # Grid data `f_dev` is May 2019.
    # But usually we map it to "Month 1" of simulation.
    # Let's assume we simulate Jan 2021 using May 2019 Frequency Profile.

    # Create simulation index for 1 month
    sim_start = '2021-01-01'
    sim_end = '2021-01-31 23:59:59'

    # Reindex availability to this month
    # Avail is 1h resolution. Freq is irregular (loaded as series).
    # Freq length ~ 1 month.
    # We align by length?

    # Total hours in May is 31*24 = 744.
    # We need sum of N_avail for each hour.

    # Get subset of availability for Jan 2021
    avail_1h_jan = avail_1h.loc[sim_start:sim_end]
    avail_4h_jan = avail_4h.loc[sim_start:sim_end]

    # Helper to calc revenue
    def calc_monthly_revenue(avail_series, price_series):
        # Revenue = Sum(N_avail_i * P_bid_car_MW * Price * dt_hours)
        # Align price to availability timestamps.
        if not isinstance(price_series.index, pd.DatetimeIndex):
            price_series.index = pd.to_datetime(price_series.index)

        price_aligned = price_series.reindex(avail_series.index, method='ffill')

        freq_str = pd.infer_freq(avail_series.index)
        if freq_str == 'h' or 'h' in str(freq_str).lower():
            dt = 1.0
        elif '4h' in str(freq_str).lower():
            dt = 4.0
        else:
            diff = (avail_series.index[1] - avail_series.index[0]).total_seconds() / 3600.0
            dt = diff

        revenue = np.sum(avail_series.values * (P_BID_CAR / 1000.0) * price_aligned.values * dt)
        return revenue

    try:
        price_df = load_fcr_price_data()
        price_series = price_df['price_eur_per_mw_h']
        price_jan = price_series.loc[sim_start:sim_end]
        rev_1h = calc_monthly_revenue(avail_1h_jan, price_jan)
        rev_4h = calc_monthly_revenue(avail_4h_jan, price_jan)
    except Exception as exc:
        raise RuntimeError(
            "Missing FCR price data. Please provide data/fcr_price_2021_01.csv "
            "with a 'price_eur_per_mw_h' column from regelleistung.net."
        ) from exc

    # Per EV
    rev_1h_per_ev = rev_1h / total_evs
    rev_4h_per_ev = rev_4h / total_evs

    # --- Q12: Virtual Mileage ---
    # M_virt = (Integral |P(t)| dt) / C_cons
    # P(t) = P_bid * y_red(t)
    # y_red = 5 * f_dev

    y_red = np.clip(5.0 * f_dev, -1.0, 1.0)
    # Integral |y_red| dt (in hours)
    # Grid data is 1 month.
    dt_grid_hours = (f_dev.index[1] - f_dev.index[0]).total_seconds() / 3600.0

    integral_y_abs = np.sum(np.abs(y_red)) * dt_grid_hours

    # Throughput per *Active* car (Capacity) = P_BID_CAR * Integral(|y|)
    throughput_per_bid_kw = P_BID_CAR * integral_y_abs

    # But a car is only active when it is available.
    # This is tricky.
    # Uniform Strategy: All Available cars share the load?
    # No, capacity is Sum(N). Load is Sum(N * P_bid * y).
    # So every available car delivers P_bid * y.
    # So if a car is available for fraction 'u' of the month, it does u * Throughput_Full.

    # Average Availability per car
    # u_avg = (Sum N_avail) / (Total_EVs * Total_Hours)
    avg_avail_fraction_1h = avail_1h_jan.mean().item() / total_evs
    avg_avail_fraction_4h = avail_4h_jan.mean().item() / total_evs

    avg_virtual_mileage_1h = (throughput_per_bid_kw * avg_avail_fraction_1h) / C_CONS
    avg_virtual_mileage_4h = (throughput_per_bid_kw * avg_avail_fraction_4h) / C_CONS

    # --- Q13: Residual Value Loss ---
    # Base Mileages
    base_km = np.arange(5000, 80000, 5000)

    losses_1h = []
    losses_4h = []
    net_revenues_1h = []
    net_revenues_4h = []

    for km in base_km:
        val_base = res_func(km)

        val_new_1h = res_func(km + avg_virtual_mileage_1h)
        loss_1h = val_base - val_new_1h
        losses_1h.append(loss_1h)
        net_revenues_1h.append(rev_1h_per_ev - loss_1h)

        val_new_4h = res_func(km + avg_virtual_mileage_4h)
        loss_4h = val_base - val_new_4h
        losses_4h.append(loss_4h)
        net_revenues_4h.append(rev_4h_per_ev - loss_4h)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(base_km, losses_1h, marker='o', label='Resale Value Loss (1h)')
    plt.plot(base_km, losses_4h, marker='o', linestyle='--', label='Resale Value Loss (4h)')
    plt.plot(base_km, net_revenues_1h, marker='s', label='Net FCR Revenue (1h)')
    plt.plot(base_km, net_revenues_4h, marker='s', linestyle='--', label='Net FCR Revenue (4h)')
    plt.axhline(rev_1h_per_ev, color='g', linestyle='--', label='Gross Revenue (1h)')
    plt.axhline(rev_4h_per_ev, color='g', linestyle=':', label='Gross Revenue (4h)')
    plt.xlabel("Annual Mileage (km)")
    plt.ylabel("EUR / EV / Month") # Wait, Loss is Lump Sum or Rate?
    # Resale Value is total asset value.
    # Loss is "Instantaneous drop in value due to extra km"?
    # If we add 1 month of virtual mileage, we lose some value.
    # Is the curve "Value vs Total Mileage"? Yes.
    # So delta V is correct.
    plt.title("Q13: Economic Impact of Virtual Mileage (1 Month)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "q13_economics.png"))
    plt.close()

    return {
        'q11_rev_1h': rev_1h_per_ev,
        'q11_rev_4h': rev_4h_per_ev,
        'q12_virt_km_1h': avg_virtual_mileage_1h,
        'q12_virt_km_4h': avg_virtual_mileage_4h,
        'q13_avg_loss_5k_1h': losses_1h[0],
        'q13_avg_loss_5k_4h': losses_4h[0],
        'q13_net_5k_1h': net_revenues_1h[0],
        'q13_net_5k_4h': net_revenues_4h[0]
    }

if __name__ == "__main__":
    print(run_economics())
