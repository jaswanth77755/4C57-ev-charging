import numpy as np
import pandas as pd

def generate_dataset(n_samples, seed, is_v2=False):
    np.random.seed(seed)
    a_norm = np.random.uniform(0.25, 1.0, n_samples) if is_v2 else np.random.uniform(0, 1.0, n_samples)
    b_norm = np.random.uniform(0, 1.0, n_samples)
    c_norm = np.random.uniform(0.25, 1.0, n_samples) if is_v2 else np.random.uniform(0, 1.0, n_samples)
    d_norm = np.random.uniform(0.25, 1.0, n_samples) if is_v2 else np.random.uniform(0, 1.0, n_samples)
    e_norm = np.random.uniform(0, 1.0, n_samples)
    f_norm = np.random.uniform(0, 0.75, n_samples) if is_v2 else np.random.uniform(0, 1.0, n_samples)
    g_norm = np.random.uniform(0, 1.0, n_samples)
    h_bin = np.random.binomial(1, 0.5, n_samples)
    
    df = pd.DataFrame()
    df['record_id'] = [f"rec_{i:04d}" for i in range(n_samples)]
    df['active_chargers'] = np.round(2 + a_norm * (24 - 2)).astype(int)
    df['mean_charging_power'] = 15 + b_norm * (90 - 15)
    df['queued_vehicles'] = np.round(0 + c_norm * (20 - 0)).astype(int)
    df['ambient_temperature'] = 20 + d_norm * (46 - 20)
    df['transformer_load'] = 20 + e_norm * (90 - 20)
    df['cooling_efficiency'] = 45 + f_norm * (100 - 45)
    df['solar_contribution'] = 0 + g_norm * (120 - 0)
    df['peak_tariff_period'] = h_bin
    
    a = (df['active_chargers'] - 2) / (24 - 2)
    b = (df['mean_charging_power'] - 15) / (90 - 15)
    c = df['queued_vehicles'] / 20.0
    d = (df['ambient_temperature'] - 20) / (46 - 20)
    e = (df['transformer_load'] - 20) / (90 - 20)
    f = (df['cooling_efficiency'] - 45) / (100 - 45)
    g = df['solar_contribution'] / 120.0
    h = df['peak_tariff_period']
    
    risk_score = (0.18 * a + 0.15 * b + 0.12 * c + 0.09 * d + 
                  0.16 * e + 0.10 * (1 - f) + 0.08 * (1 - g) + 
                  0.05 * h + 0.16 * a * b)
    noise = np.random.normal(0, 0.09, n_samples)
    df['curtailment_required'] = ((risk_score + noise) >= 0.53).astype(int)
    return df

if __name__ == "__main__":
    df_v1 = generate_dataset(800, seed=42, is_v2=False)
    df_v2 = generate_dataset(400, seed=43, is_v2=True)
    df_v1.to_csv("dataset_v1.csv", index=False)
    df_v2.to_csv("dataset_v2.csv", index=False)
    print("Generated dataset_v1.csv and dataset_v2.csv")
