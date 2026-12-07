import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import joblib
from feature_store import engineer_features

def main():
    df_v1 = pd.read_csv("dataset_v1.csv")
    df_v1 = engineer_features(df_v1)
    
    X = df_v1.drop(columns=['record_id', 'curtailment_required'])
    y = df_v1['curtailment_required']
    
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=21)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=21)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    
    joblib.dump(rf_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Model and scaler trained and saved successfully.")

if __name__ == "__main__":
    main()
    
