# ============================================================
# Weight & Biases hyperparameter tuning script
# Video Game Sales Predictor final project
# ============================================================
#
# Run this in terminal:
#   pip install -r requirements.txt
#   wandb login
#   python run_wandb_experiments.py
#
# It will:
#   1. load vgsales.csv
#   2. clean the data
#   3. train multiple model + hyperparameter combinations
#   4. log metrics to Weight & Biases
#   5. save wandb_results.csv for the Streamlit app
# ============================================================

import json
import math
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

try:
    import wandb
except ImportError:
    wandb = None
    print("wandb is not installed. The script will still create wandb_results.csv locally.")


PROJECT_NAME = "video-game-sales-predictor"
RANDOM_STATE = 42
INPUT_COLUMNS = ["Platform", "Genre", "Publisher", "Year"]
TARGET = "Global_Sales"


class HistoricalSalesEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, columns=("Platform", "Genre", "Publisher"), year_col="Year", smoothing=10):
        self.columns = list(columns)
        self.year_col = year_col
        self.smoothing = smoothing

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        self.global_mean_ = float(np.mean(y))
        self.maps_mean_ = {}
        self.maps_count_ = {}

        for col in self.columns:
            key = X[col].astype(str).fillna("Unknown")
            stats = (
                pd.DataFrame({col: key, "target": y})
                .groupby(col)["target"]
                .agg(["mean", "count"])
            )

            smooth_mean = (
                stats["count"] * stats["mean"] + self.smoothing * self.global_mean_
            ) / (stats["count"] + self.smoothing)

            self.maps_mean_[col] = smooth_mean.to_dict()
            self.maps_count_[col] = stats["count"].to_dict()

        self.max_year_ = int(pd.to_numeric(X[self.year_col], errors="coerce").max())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        year = pd.to_numeric(X[self.year_col], errors="coerce").fillna(self.max_year_)

        features = pd.DataFrame(index=X.index)
        features["Year"] = year
        features["Years_Since_1980"] = year - 1980
        features["Is_Modern_Era"] = (year >= 2005).astype(int)
        features["Is_HD_Era"] = (year >= 2013).astype(int)

        for col in self.columns:
            key = X[col].astype(str).fillna("Unknown")

            features[f"{col}_Historical_LogSales"] = (
                key.map(self.maps_mean_[col]).fillna(self.global_mean_)
            )

            features[f"{col}_Release_Count"] = np.log1p(
                key.map(self.maps_count_[col]).fillna(0)
            )

        return features.values


def make_preprocessor():
    return Pipeline([
        ("encoder", HistoricalSalesEncoder()),
        ("scale", StandardScaler()),
    ])


def load_clean_data(path="vgsales.csv"):
    df = pd.read_csv(path)

    # Keep rows that have the inputs needed for our prediction problem.
    df = df.dropna(subset=["Year", "Publisher"]).copy()
    df["Year"] = df["Year"].astype(int)

    return df


def get_experiments():
    experiments = []

    for alpha in [0.1, 1.0, 3.0, 10.0]:
        experiments.append({
            "model_name": "Ridge Regression",
            "estimator": Ridge(alpha=alpha, random_state=RANDOM_STATE),
            "params": {"alpha": alpha},
        })

    for depth in [5, 8, 12, None]:
        experiments.append({
            "model_name": "Decision Tree",
            "estimator": DecisionTreeRegressor(
                max_depth=depth,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
            ),
            "params": {"max_depth": depth, "min_samples_leaf": 20},
        })

    for n_estimators in [50, 100]:
        for max_depth in [8, 12]:
            experiments.append({
                "model_name": "Random Forest",
                "estimator": RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=3,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
                "params": {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "min_samples_leaf": 3,
                },
            })

    for n_estimators in [100, 160]:
        for learning_rate in [0.03, 0.05]:
            experiments.append({
                "model_name": "Gradient Boosting",
                "estimator": GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=3,
                    random_state=RANDOM_STATE,
                ),
                "params": {
                    "n_estimators": n_estimators,
                    "learning_rate": learning_rate,
                    "max_depth": 3,
                },
            })

    for n_neighbors in [5, 10, 15, 25]:
        experiments.append({
            "model_name": "KNN Regressor",
            "estimator": KNeighborsRegressor(n_neighbors=n_neighbors),
            "params": {"n_neighbors": n_neighbors},
        })

    return experiments


def main():
    df = load_clean_data()

    X = df[INPUT_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)

    results = []

    for i, exp in enumerate(get_experiments(), start=1):
        run_id = f"run_{i:02d}"
        model_name = exp["model_name"]
        params = exp["params"]

        config = {
            "model": model_name,
            **params,
            "target_transform": "log1p(Global_Sales)",
            "test_size": 0.20,
            "random_state": RANDOM_STATE,
        }

        run = None
        if wandb is not None:
            run = wandb.init(
                project=PROJECT_NAME,
                name=f"{run_id}_{model_name.replace(' ', '_')}",
                config=config,
                reinit=True,
            )

        start = time.time()

        pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", exp["estimator"]),
        ])

        pipe.fit(X_train, y_train_log)

        pred_log = pipe.predict(X_test)
        pred_sales = np.expm1(pred_log).clip(0)

        metrics = {
            "run_id": run_id,
            "model": model_name,
            "params": json.dumps(params),
            "log_mae": mean_absolute_error(y_test_log, pred_log),
            "log_rmse": math.sqrt(mean_squared_error(y_test_log, pred_log)),
            "log_r2": r2_score(y_test_log, pred_log),
            "mae_millions": mean_absolute_error(y_test, pred_sales),
            "rmse_millions": math.sqrt(mean_squared_error(y_test, pred_sales)),
            "r2_original_scale": r2_score(y_test, pred_sales),
            "training_seconds": round(time.time() - start, 3),
        }

        results.append(metrics)

        print(
            f"{run_id} | {model_name:18s} | "
            f"log_r2={metrics['log_r2']:.4f} | "
            f"log_rmse={metrics['log_rmse']:.4f}"
        )

        if wandb is not None:
            wandb.log(metrics)
            wandb.finish()

    results_df = pd.DataFrame(results).sort_values("log_r2", ascending=False)
    results_df.to_csv("wandb_results.csv", index=False)

    print("\nSaved local experiment results to wandb_results.csv")
    print("\nBest run:")
    print(results_df.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
