import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 2. Train–test split (70/30)
# -----------------------------
def split_train_test_random(df: pd.DataFrame, train_frac: float = 0.7, seed: int = 42):
    """
    Add a random column, sort by it, and split into train/test
    """
    # Create a random number generator
    rng = np.random.default_rng(seed)
    # Make a copy so the original data won't be affected
    df = df.copy()
    # Create a random column
    df["rand"] = rng.random(len(df))
    # Sorts by the random number
    df = df.sort_values("rand").reset_index(drop=True)

    n_total = len(df)
    n_train = int(train_frac * n_total)

    train = df.iloc[:n_train].copy()
    test = df.iloc[n_train:].copy()

    print(f"Train size: {len(train)}, Test size: {len(test)}")
    return train, test

# -----------------------------
# 3. Spearman correlation (H1)
# -----------------------------
def spearman_for_df(train: pd.DataFrame):
    """
    Spearman correlation between log(volume) and log(approval_days)
    on the TRAIN set – this is for H1.
    """
    rho, pval = spearmanr(train["volume_log"], train["approval_days_log"])
    print("\n--- SPEARMAN CORRELATION (TRAIN, log–log) ---")
    print(f"Spearman rho (train): {rho:.4f}")
    print(f"p-value:              {pval:.4e}")
    return rho, pval

# -----------------------------
# 4. Train Linear Regression model
# -----------------------------
def train_linear_model(train: pd.DataFrame) -> LinearRegression:
    """
    Train a simple linear regression model using the TRAIN set only.
    """
    X_train = train[["volume_log"]].to_numpy()
    y_train = train["approval_days_log"].to_numpy()

    model = LinearRegression()
    model.fit(X_train, y_train)

    print("\n--- LINEAR REGRESSION (TRAIN, log–log) ---")
    print(f"Intercept (beta0): {model.intercept_:.4f}")
    print(f"Slope     (beta1): {model.coef_[0]:.4f}")
    return model
# -----------------------------
# 5. Evaluate model (MSE, RMSE, R²)
# -----------------------------
def evaluate_model(model: LinearRegression, train: pd.DataFrame, test: pd.DataFrame):
    """
    Compute predictions, errors, MSE, RMSE, and R² for both TRAIN and TEST sets.
    """

    def eval_split(df_set: pd.DataFrame, name: str):
        X = df_set[["volume_log"]].to_numpy()
        y = df_set["approval_days_log"].to_numpy()
        y_pred = model.predict(X)

        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, y_pred)

        print(f"\n{name} performance:")
        print(f"  MSE:  {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²:   {r2:.4f}")

        df_set["y_pred"] = y_pred
        df_set["error"] = y - y_pred
        df_set["sq_error"] = df_set["error"] ** 2

        if name.upper() == "TEST":
            print(f"  Actual values (first 10):    {y[:10]}")
            print(f"  Predicted values (first 10): {y_pred[:10]}")

        return mse, rmse, r2,

    print("\n--- MODEL PERFORMANCE (log scale) ---")
    train_metrics = eval_split(train, "TRAIN")
    test_metrics = eval_split(test, "TEST")
    
    return {
        "train": 
        {
            "mse": train_metrics[0],
            "rmse": train_metrics[1],
            "r2": train_metrics[2],
        },
        "test": 
        {
            "mse": test_metrics[0],
            "rmse": test_metrics[1],
            "r2": test_metrics[2],
        },
    }

# -----------------------------
# 7. PER-SEASON pipeline
# -----------------------------
def run_seasonal_model_pipeline(df_daily):
    """
    Per-season analysis:
    For each season (Spring, Summer, Fall, Winter):
      - Subset df_clean to that season
      - 70/30 train-test split
      - Spearman on TRAIN
      - LinearRegression on TRAIN
      - MSE, RMSE, R² on TRAIN and TEST

    Returns a DataFrame with one row per season.
    """
    df_clean = df_daily

    seasons = sorted(df_clean["season"].dropna().unique())
    results = []

    for season in seasons:
        print("\n" + "=" * 60)
        print(f"SEASON: {season}")
        print("=" * 60)

        df_season = df_clean[df_clean["season"] == season].copy()
        print(f"Season {season} N: {len(df_season)}")

        # If too few days, skip
        if len(df_season) < 50:
            print(f"Skipping {season}: not enough days for a stable model.")
            continue

        # Train/test split inside this season
        train_s, test_s = split_train_test_random(df_season, train_frac=0.7, seed=42)

        # Spearman for this season (H2 – consistent positive association)
        print(f"\nSpearman (TRAIN, {season}):")
        rho_s, p_s = spearman_for_df(train_s)

        # Regression model for this season
        print(f"\nLinear Regression (TRAIN, {season}):")
        model_s = train_linear_model(train_s)

        # Evaluation for this season
        metrics_s = evaluate_model(model_s, train_s, test_s)

        # Store summary for the season
        results.append({
            "season": season,
            "n_days": len(df_season),
            "spearman_rho_train": rho_s,
            "spearman_p_train": p_s,
            "beta0": model_s.intercept_,
            "beta1": model_s.coef_[0],
            "train_mse": metrics_s["train"]["mse"],
            "train_rmse": metrics_s["train"]["rmse"],
            "train_r2": metrics_s["train"]["r2"],
            "test_mse": metrics_s["test"]["mse"],
            "test_rmse": metrics_s["test"]["rmse"],
            "test_r2": metrics_s["test"]["r2"],
        })

    # Create summary table
    results_df = pd.DataFrame(results)
    

    print("\n=== SEASONAL SUMMARY ===")
    print(results_df)

    return results_df

def run_daily_model_pipeline(df_daily):
    
    df_clean = df_daily
    train, test = split_train_test_random(df_clean, train_frac=0.7, seed=42)

    print("\n--- GLOBAL SPEARMAN (TRAIN, log–log) ---")
    rho, pval = spearman_for_df(train)

    print("\n--- GLOBAL LINEAR REGRESSION (TRAIN, log–log) ---")
    model = train_linear_model(train)

    metrics = evaluate_model(model, train, test)    

    return {
        "spearman_rho_train": rho,
        "spearman_p_train": pval,
        "metrics": metrics,
    }