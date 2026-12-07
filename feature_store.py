import pandas as pd

def engineer_features(df):
    df_feat = df.copy()
    df_feat['power_load_interaction'] = df_feat['active_chargers'] * df_feat['mean_charging_power']
    df_feat['thermal_stress_index'] = df_feat['ambient_temperature'] / (df_feat['cooling_efficiency'] + 1e-5)
    return df_feat
