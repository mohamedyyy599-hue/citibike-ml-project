from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    PrecisionRecallDisplay,
)
from train import (
    load_data,
    prepare_and_validate_data,
    train_baseline_model,
    train_ridge_model,
    train_logistic_model,
)
from prioritize import compute_historical_imbalance, rank_stations

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models" / "small"

FEATURES = [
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


def load_splits():
    return load_data()


def summarize_splits_and_plot(train_df, val_df, test_df):
    summary = pd.DataFrame({
        "Split": ["Train", "Validation", "Test"],
        "Rows": [len(train_df), len(val_df), len(test_df)],
        "Stations": [
            train_df["station_id"].nunique(),
            val_df["station_id"].nunique(),
            test_df["station_id"].nunique(),
        ],
        "Start": [train_df["hour"].min(), val_df["hour"].min(), test_df["hour"].min()],
        "End": [train_df["hour"].max(), val_df["hour"].max(), test_df["hour"].max()],
        "High-Risk Rate (%)": [
            round(train_df["target_high_risk_2h"].mean() * 100, 2),
            round(val_df["target_high_risk_2h"].mean() * 100, 2),
            round(test_df["target_high_risk_2h"].mean() * 100, 2),
        ],
    })

    hourly = train_df.groupby(["hour_of_day", "is_weekend"])["departures"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hourly.index, hourly[0], marker="o", label="Weekday")
    ax.plot(hourly.index, hourly[1], marker="s", linestyle="--", label="Weekend")
    ax.set_title("Average Hourly Station Departures (Weekday vs. Weekend)")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Departures")
    ax.set_xticks(range(0, 24))
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

    return summary


def evaluate_task1_demand(train_df, val_df, test_df):
    X_train, y_tr_2h, X_val, y_va_2h, X_test, y_te_2h = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_departures_2h"
    )
    _, _, _, y_va_6h, _, y_te_6h = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_departures_6h"
    )

    dt_2h = train_baseline_model(X_train, y_tr_2h, X_val, y_va_2h)
    ridge_2h = train_ridge_model(X_train, y_tr_2h, X_val, y_va_2h)
    lgbm_2h = joblib.load(MODELS_DIR / "lgbm_regressor_2h.pkl")
    lgbm_6h = joblib.load(MODELS_DIR / "lgbm_regressor_6h.pkl")

    rows = []
    for name, model, y_v, y_t in [
        ("Decision Tree (2h Baseline)", dt_2h, y_va_2h, y_te_2h),
        ("Ridge Regression (2h Linear)", ridge_2h, y_va_2h, y_te_2h),
        ("LightGBM Regressor (2h)", lgbm_2h, y_va_2h, y_te_2h),
        ("LightGBM Regressor (6h)", lgbm_6h, y_va_6h, y_te_6h),
    ]:
        vp, tp = model.predict(X_val), model.predict(X_test)
        rows.append({
            "Model": name,
            "Val MAE": round(mean_absolute_error(y_v, vp), 4),
            "Val RMSE": round(root_mean_squared_error(y_v, vp), 4),
            "Test MAE": round(mean_absolute_error(y_t, tp), 4),
            "Test RMSE": round(root_mean_squared_error(y_t, tp), 4),
        })

    imp = pd.Series(lgbm_2h.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    imp.plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title("LightGBM Regressor (2h) — Feature Importance")
    ax.set_xlabel("Split Importance")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return pd.DataFrame(rows)


def evaluate_task2_risk(train_df, val_df, test_df):
    X_train, y_tr_2h, X_val, y_va_2h, X_test, y_te_2h = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_high_risk_2h"
    )
    _, _, _, y_va_6h, _, y_te_6h = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_high_risk_6h"
    )

    log_2h = train_logistic_model(X_train, y_tr_2h, X_val, y_va_2h)
    lgbm_2h = joblib.load(MODELS_DIR / "lgbm_classifier_2h.pkl")
    lgbm_6h = joblib.load(MODELS_DIR / "lgbm_classifier_6h.pkl")

    rows = []
    for name, model, y_v, y_t in [
        ("Logistic Regression (2h Linear)", log_2h, y_va_2h, y_te_2h),
        ("LightGBM Classifier (2h)", lgbm_2h, y_va_2h, y_te_2h),
        ("LightGBM Classifier (6h)", lgbm_6h, y_va_6h, y_te_6h),
    ]:
        vp = model.predict_proba(X_val)[:, 1]
        tp = model.predict_proba(X_test)[:, 1]
        t_pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Val PR-AUC": round(average_precision_score(y_v, vp), 4),
            "Test PR-AUC": round(average_precision_score(y_t, tp), 4),
            "Test Recall": round(recall_score(y_t, t_pred), 4),
            "Test Precision": round(precision_score(y_t, t_pred), 4),
            "Test F1": round(f1_score(y_t, t_pred), 4),
        })

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    PrecisionRecallDisplay.from_estimator(log_2h, X_test, y_te_2h, name="Logistic (2h)", linestyle="--", ax=ax)
    PrecisionRecallDisplay.from_estimator(lgbm_2h, X_test, y_te_2h, name="LightGBM (2h)", ax=ax)
    PrecisionRecallDisplay.from_estimator(lgbm_6h, X_test, y_te_6h, name="LightGBM (6h)", ax=ax)
    ax.set_title("Precision-Recall Curves (Test Set)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return pd.DataFrame(rows)


def evaluate_task3_prioritization(train_df, test_df, top_n=10):
    reg_2h = joblib.load(MODELS_DIR / "lgbm_regressor_2h.pkl")
    clf_2h = joblib.load(MODELS_DIR / "lgbm_classifier_2h.pkl")
    hist_df = compute_historical_imbalance(train_df)

    target_hour = test_df["hour"].max()
    df_current = test_df[test_df["hour"] == target_hour].copy()
    top_df = rank_stations(df_current, reg_2h, clf_2h, hist_df, FEATURES).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_df = top_df.iloc[::-1]
    ax.barh(plot_df["station_id"].astype(str), plot_df["priority_score"], color="#d62728")
    ax.set_xlim(0, 1.05)
    ax.set_title(f"Top {top_n} Priority Stations for Rebalancing ({target_hour})")
    ax.set_xlabel("Composite Priority Score")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return top_df