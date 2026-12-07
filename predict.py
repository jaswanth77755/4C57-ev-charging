import argparse
import pandas as pd
import joblib
from feature_store import engineer_features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    df_feat = engineer_features(df)
    
    feature_cols = [c for c in df_feat.columns if c not in ['record_id', 'curtailment_required']]
    X = df_feat[feature_cols]
    
    scaler = joblib.load("scaler.pkl")
    model = joblib.load("best_model.pkl")
    
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    
    output_df = pd.DataFrame({
        'record_id': df['record_id'],
        'prediction': preds
    })
    output_df.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

if __name__ == "__main__":
    main()
