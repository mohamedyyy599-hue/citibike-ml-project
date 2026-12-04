import pandas as pd
import joblib
from pathlib import Path 


def compute_historical_imbalance(train_df: pd.DataFrame):
    new_df = train_df.copy()
    new_df = new_df.groupby('station_id')['target_high_risk_2h'].mean().rename('hist_imbalance_rate').reset_index()
    return new_df

def rank_stations(df_current, reg_model, clf_model, hist_df, feature_cols):
    df = df_current.copy()
    df['pred_demand_2h'] = reg_model.predict(df[feature_cols])
    df['pred_risk_prob_2h'] = clf_model.predict_proba(df[feature_cols])[:, 1]
    df_merged = pd.merge(df, hist_df, on='station_id', how='left' )
    df_merged['hist_imbalance_rate'] = df_merged['hist_imbalance_rate'].fillna(0)
    df_merged['demand_ratio'] = (df_merged['pred_demand_2h'] / df_merged['capacity'].clip(lower=1)).clip(upper=1.0)
    df_merged['priority_score'] = (0.5 * df_merged['pred_risk_prob_2h']) + (0.3 * df_merged['demand_ratio'] ) + (0.2 * df_merged['hist_imbalance_rate'])
    df_merged = df_merged.sort_values('priority_score', ascending=False)
    return df_merged[['station_id', 'hour', 'capacity', 'pred_demand_2h', 'pred_risk_prob_2h', 'hist_imbalance_rate', 'priority_score']]    


if __name__ == "__main__":
    features = [
        "hour_of_day",
        "day_of_week",
        "month",
        "is_weekend",
        "capacity",
        "temperature_2m (°C)",
        "precipitation (mm)",
        "windspeed_10m (km/h)",
        "departures_lag_1h",
        "departures_lag_24h",
        "departures_lag_168h",
        "departures_rolling_mean_24h",
    ]

    base_dir = Path(__file__).resolve().parent.parent
    train_df = pd.read_parquet(base_dir / "data" / "processed_small" / "train.parquet")
    test_df = pd.read_parquet(base_dir / "data" / "processed_small" / "test.parquet")

    reg_model = joblib.load(base_dir / "models" / "small" / "lgbm_regressor_2h.pkl")
    clf_model = joblib.load(base_dir / "models" / "small" / "lgbm_classifier_2h.pkl")

    hist_df = compute_historical_imbalance(train_df)

    latest_hour = test_df["hour"].max()
    df_current = test_df[test_df["hour"] == latest_hour].copy()

    ranked_stations = rank_stations(df_current, reg_model, clf_model, hist_df, features)
    print(f"Top 10 Priority Stations at {latest_hour}:")
    print(ranked_stations.head(10).to_string(index=False))
    