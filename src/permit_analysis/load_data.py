# Imports clean and ready for importing
import os
import pandas as pd
import numpy as np


def load_daily_and_permit_data(
        daily_file="volume_daily.csv",
        permits_file="individual_permits.csv"
    ):

    # -------------------------------------------------------
    # Resolve absolute paths relative to THIS script location
    # -------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "..", "..", "data")
    daily_path = os.path.join(data_dir, daily_file)
    permits_path = os.path.join(data_dir, permits_file)

    # -----------------------------
    # Load Daily Aggregated Data
    # -----------------------------
    if not os.path.exists(daily_path):
        raise FileNotFoundError(
            f"The file '{daily_file}' is missing.\n"
            f"Place it here:\n{script_dir}"
        )
       
    df_daily = pd.read_csv(daily_path)

    # Standardize and convert date columns
    df_daily["Year"] = df_daily["Year"].astype(int)
    df_daily["Month"] = df_daily["Month"].astype(int)
    df_daily["Day"] = df_daily["Day"].astype(int)

    print("Individual daily data loaded:")
    print(f"Rows: {len(df_daily)}")
    print(f"Name Cols: {list(df_daily.columns)}")

    # ------------------------------------------
    # Load Individual Permit Data
    # ------------------------------------------
    if not os.path.exists(permits_path):
        raise FileNotFoundError(
            f"The file '{permits_file}' is missing.\n"
            f"Place it here:\n{script_dir}"
        )    
       
    df_permits = pd.read_csv(permits_path)

    # Ensure numeric
    df_permits["approval_days"] = df_permits["approval_days"].astype(float)

    print("Individual permit data loaded:")
    print(f"Rows: {len(df_permits)}")
    print(f"Name Cols: {list(df_permits.columns)}")


    return df_daily, df_permits
