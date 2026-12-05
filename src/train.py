import pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression



from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    average_precision_score,
    f1_score,
    classification_report,
)
import lightgbm as lgb
import joblib













def load_data():
    train_path = Path(__file__).parent.parent / "data" / "processed_small" / "train.parquet"
    test_path = Path(__file__).parent.parent / "data" / "processed_small" / "test.parquet"
    val_path = Path(__file__).parent.parent / "data" / "processed_small" / "val.parquet"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    val_df = pd.read_parquet(val_path)
    return train_df, val_df, test_df


def prepare_and_validate_data(train_df, val_df, test_df, target: str):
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

    X_train = train_df[features]
    X_test = test_df[features]
    X_val = val_df[features]

    y_train = train_df[target]
    y_test = test_df[target]
    y_val = val_df[target]

    print(f"X_train: {X_train.shape}\n")
    print(f"X_test: {X_test.shape}\n")
    print(f"X_val: {X_val.shape}\n")

    print(f"y_train: {y_train.shape}\n")
    print(f"y_test: {y_test.shape}\n")
    print(f"y_val: {y_val.shape}\n")

    # 1. Check Target Leakage
    assert "target_departures_2h" not in features
    assert "target_departures_6h" not in features
    assert {"target_high_risk_2h", "target_high_risk_6h", "net_flow_2h", "net_flow_6h"}.isdisjoint(features)

    # 2. Check Current-State Leakage
    assert "departures" not in features
    assert "arrivals" not in features

    # 3. Check Identifier Leakage
    assert "station_id" not in features
    assert "hour" not in features

    for col in X_train.columns:
        assert pd.api.types.is_numeric_dtype(X_train[col]), (
            f"{col} is not a numeric value"
        )

    assert train_df["hour"].max() < val_df["hour"].min(), "Data leakage: train overlaps with validation!"
    assert val_df["hour"].max() < test_df["hour"].min(), "Data leakage: validation overlaps with test!"

    return X_train, y_train, X_val, y_val, X_test, y_test


def train_ridge_model(X_train, y_train, X_val, y_val):
    pip = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
        
        ]
    )
    pip.fit(X_train,y_train)

    model_pred = pip.predict(X_val)

    MAE = mean_absolute_error(y_pred=model_pred, y_true=y_val)
    print(f"mae: {MAE}")
    RMSE = root_mean_squared_error(y_pred=model_pred, y_true=y_val)
    print(f"rsme: {RMSE}")
    return pip
    


def train_baseline_model(X_train, y_train, X_val, y_val):
    model = DecisionTreeRegressor(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_true=y_val, y_pred=y_pred)
    rmse = root_mean_squared_error(y_true=y_val, y_pred=y_pred)
    print(f"Baseline MAE: {mae:.4f}")
    print(f"Baseline RMSE: {rmse:.4f}")
    return model

def train_lightgbm_classifier(X_train, y_train, X_val, y_val):
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    y_probs = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    print(f"Validation PR-AUC: {average_precision_score(y_val, y_probs):.4f}")
    print(f"Validation F1 Score: {f1_score(y_val, y_pred):.4f}")
    return model


def train_lightgbm_model(X_train, y_train, X_val, y_val):
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_true=y_val, y_pred=y_pred)
    rmse = root_mean_squared_error(y_true=y_val, y_pred=y_pred)
    print(f"LightGBM MAE: {mae:.4f}")
    print(f"LightGBM RMSE: {rmse:.4f}")
    importances = pd.DataFrame(
        {"feature": X_train.columns, "importance": model.feature_importances_}
    )
    print(importances.sort_values(by="importance", ascending=False).head(5))
    return model




def train_logistic_model(X_train, y_train, X_val, y_val):
    pip = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42))
        
        ]
    )
    pip.fit(X_train,y_train)

    risk_probs = pip.predict_proba(X_val)[:, 1]
    y_val_pred = pip.predict(X_val)

    pr_auc = average_precision_score(y_val, risk_probs)
    print(f"pr_auc: {pr_auc}")
    validation_f1_score = f1_score(y_true=y_val, y_pred=y_val_pred)
    print(f"f1: {validation_f1_score}")
    return pip
    


    





if __name__ == "__main__":
    Path("models/small").mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = load_data()

    # ==========================================
    # Task 1A: 2-Hour Demand Regressor
    # ==========================================
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_departures_2h"
    )
    print("Training Baseline Model (Decision Tree - 2h)...")
    baseline_model = train_baseline_model(X_train, y_train, X_val, y_val)

    print("\nTraining Linear Model (Ridge - 2h)...")
    ridge_2h = train_ridge_model(X_train, y_train, X_val, y_val)

    print("\nTraining LightGBM Regressor (2h)...")
    lgbm_reg_2h = train_lightgbm_model(X_train, y_train, X_val, y_val)
    y_pred_2h = lgbm_reg_2h.predict(X_test)
    print(f"Test MAE (2h): {mean_absolute_error(y_test, y_pred_2h):.4f}")
    print(f"Test RMSE (2h): {root_mean_squared_error(y_test, y_pred_2h):.4f}")
    joblib.dump(lgbm_reg_2h, "models/small/lgbm_regressor_2h.pkl")

    # ==========================================
    # Task 1B: 6-Hour Demand Regressor
    # ==========================================
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_departures_6h"
    )
    print("\nTraining LightGBM Regressor (6h)...")
    lgbm_reg_6h = train_lightgbm_model(X_train, y_train, X_val, y_val)
    y_pred_6h = lgbm_reg_6h.predict(X_test)
    print(f"Test MAE (6h): {mean_absolute_error(y_test, y_pred_6h):.4f}")
    print(f"Test RMSE (6h): {root_mean_squared_error(y_test, y_pred_6h):.4f}")
    joblib.dump(lgbm_reg_6h, "models/small/lgbm_regressor_6h.pkl")

    # ==========================================
    # Task 2A: 2-Hour High-Risk Classifier
    # ==========================================
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_high_risk_2h"
    )
    print("\nTraining Linear Classifier (Logistic Regression - 2h)...")
    log_clf_2h = train_logistic_model(X_train, y_train, X_val, y_val)

    print("\nTraining LightGBM Classifier (2h High-Risk)...")
    lgbm_clf_2h = train_lightgbm_classifier(X_train, y_train, X_val, y_val)
    y_pred_clf_2h = lgbm_clf_2h.predict(X_test)
    y_probs_clf_2h = lgbm_clf_2h.predict_proba(X_test)[:, 1]
    print(f"Test PR-AUC (2h): {average_precision_score(y_test, y_probs_clf_2h):.4f}")
    print(classification_report(y_test, y_pred_clf_2h))
    joblib.dump(lgbm_clf_2h, "models/small/lgbm_classifier_2h.pkl")

    # ==========================================
    # Task 2B: 6-Hour High-Risk Classifier
    # ==========================================
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_and_validate_data(
        train_df, val_df, test_df, target="target_high_risk_6h"
    )
    print("\nTraining LightGBM Classifier (6h High-Risk)...")
    lgbm_clf_6h = train_lightgbm_classifier(X_train, y_train, X_val, y_val)
    y_pred_clf_6h = lgbm_clf_6h.predict(X_test)
    y_probs_clf_6h = lgbm_clf_6h.predict_proba(X_test)[:, 1]
    print(f"Test PR-AUC (6h): {average_precision_score(y_test, y_probs_clf_6h):.4f}")
    print(classification_report(y_test, y_pred_clf_6h))
    joblib.dump(lgbm_clf_6h, "models/small/lgbm_classifier_6h.pkl")