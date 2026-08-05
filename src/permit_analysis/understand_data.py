import os
import pandas as pd
import numpy as np
from IPython.display import display
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import normaltest

# ---------------------------------------------------------
# 1. Analyze Missing Values
# ---------------------------------------------------------

def analyze_missing_values(df_daily, df_permits):

    results = {}

    # ---------------------------------------------------------
    # Missing values in PERMITS dataset
    # ---------------------------------------------------------
    if df_permits is not None:

        # % missing values
        permit_missing_percentage = (round(df_permits.isnull().mean() * 100, 2).sort_values(ascending=False))
        print(f"\nPercentage of missing values for df_permits:\n{permit_missing_percentage}\n")

        # Status associated with missing approval_days
        status_missing_values = df_permits.loc[df_permits['approval_days'].isnull(),'status_name']
        status_missing_counts = status_missing_values.value_counts()
        print("Status for missing approval_days:\n", status_missing_counts, "\n")

        # Drop missing values
        df_permits_whitout_ms = df_permits.dropna()
        print("\nClean permits dataframe info:")
        print(df_permits_whitout_ms.info())

        # Store results
        results["permit_missing_percentage"] = permit_missing_percentage
        results["status_missing_counts"] = status_missing_counts
        results["df_permits_clean"] = df_permits_whitout_ms

    else:
        print("\nNo permit data provided; skipping permit analysis.")
        results["permit_missing_percentage"] = None
        results["status_missing_counts"] = None
        results["df_permits_clean"] = None

    # ---------------------------------------------------------
    # Missing values in DAILY dataset
    # ---------------------------------------------------------
    daily_missing_percentage = (round(df_daily.isnull().mean() * 100, 2).sort_values(ascending=False))
    print(f"\nPercentage of missing values for df_daily:\n{daily_missing_percentage}\n")

    results["daily_missing_percentage"] = daily_missing_percentage

    return results

# ---------------------------------------------------------
# 2. Analyze Duplicated + Inconsistencies
# ---------------------------------------------------------

def analyze_duplicated_inconsistencies_values(df_daily, df_permits_whitout_ms):
    
    # Duplicates in df_daily
    print(f"There are {len(df_daily[df_daily.duplicated()])} duplicated rows")

    # Duplicates in df_permits_whitout_ms
    print(f"There are {len(df_permits_whitout_ms[df_permits_whitout_ms.duplicated()])} duplicated rows")

    # Inconsistencies (issued_date < application_date)
    inconsistencies = df_permits_whitout_ms[df_permits_whitout_ms['issued_date'] < df_permits_whitout_ms['application_date']]
    print(f'There are {len(inconsistencies)} observations with incorrect data')

    # Since there is no way to know what is the correct and it is not
    # significant, we discard them

    # Remove inconsistencies
    clean_df_permits =  df_permits_whitout_ms[df_permits_whitout_ms['issued_date'] >= df_permits_whitout_ms['application_date']]
    print(f'The new length of the dataset is {len(clean_df_permits)} observations')

    return clean_df_permits

# ---------------------------------------------------------
# 2. Descriptive Statistics
# ---------------------------------------------------------

def descriptive_statistics(df_daily):

    results = {}

     # Validate required columns
    required_cols = ["volume", "approval_days", "season"]
    missing = [col for col in required_cols if col not in df_daily.columns]

    if missing:
        raise ValueError(f"Missing required columns in df_daily: {missing}")

    # Overall statistics
    print("\nOverall Statistics")
    stats_volume = round(df_daily['volume'].describe(),2)
    print("\nVolume:")
    display(stats_volume)
    
    stats_approval_days = round(df_daily['approval_days'].describe(),2)
    print("\nApproval Days:")
    display(stats_approval_days)
    
    results["stats_volume"] = stats_volume
    results["stats_approval_days"] = stats_approval_days

    #Statistics by season
    print("\nStatistics by Season")
    stats_season_volume = (df_daily.groupby('season', observed=False)[['volume']].describe())
    print("\nVolume by Season:")
    display(round(stats_season_volume,2))
    print("\n")
    stats_season_days = (df_daily.groupby('season', observed=False)[['approval_days']].describe())
    print("Approval_days by Season:")
    display(round(stats_season_days,2))

    results["stats_season_volume"] = stats_season_volume
    print("\n")
    results["stats_season_days"] = stats_season_days
    
    return results



# ---------------------------------------------------------
# 4. Checking Outliers
# ---------------------------------------------------------

def checking_outliers(df_daily, columns_to_analyze):

# METHOD IQR (INTERQUARTILE RANGE)

    print("METHOD: IQR (Interquartile Range)\n")
    
    results = {}
    detailed_outliers = {}

    for column in columns_to_analyze:

        print(f"VARIABLE: {column}")
   
        # Remove null values
        data = df_daily[column].dropna()
        n = len(data)

        # Basic stats
        mean_val = data.mean()
        median_val = data.median()
        std_val = data.std()
    
        print(f"\nSample size: {n}")
        print(f"Mean: {mean_val:.4f} | Median: {median_val:.4f} | Std: {std_val:.4f}")
    
        # Quartiles
        Q1 = data.quantile(0.25)
        Q2 = data.quantile(0.50)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
    
        # Mild outliers (1.5 × IQR)
        lower_mild = Q1 - 1.5 * IQR
        upper_mild = Q3 + 1.5 * IQR
        outliers_mild = data[(data < lower_mild) | (data > upper_mild)]
    
        # Extreme outliers (3 × IQR)
        lower_extreme = Q1 - 3 * IQR
        upper_extreme = Q3 + 3 * IQR
        outliers_extreme = data[(data < lower_extreme) | (data > upper_extreme)]
    
        print(f"\nQuartiles: Q1={Q1:.4f} | Q2={Q2:.4f} | Q3={Q3:.4f} | IQR={IQR:.4f}")
        print(f"Mild bounds: [{lower_mild:.4f}, {upper_mild:.4f}]")
        print(f"Extreme bounds: [{lower_extreme:.4f}, {upper_extreme:.4f}]")
        print(f"\nMild outliers: {len(outliers_mild)} ({len(outliers_mild)/n*100:.2f}%)")
        print(f"Extreme outliers: {len(outliers_extreme)} ({len(outliers_extreme)/n*100:.2f}%)")
    
        # Print values only if small list
        if len(outliers_mild) > 0 and len(outliers_mild) <= 10:
            print(f"Mild outlier values: {sorted(outliers_mild.values)}")

        results[column] = {
            "sample_size": n,
            "mean": mean_val,
            "median": median_val,
            "std": std_val,
            "Q1": Q1,
            "Q2": Q2,
            "Q3": Q3,
            "IQR": IQR,
            "mild_lower": lower_mild,
            "mild_upper": upper_mild,
            "extreme_lower": lower_extreme,
            "extreme_upper": upper_extreme,
            "num_mild_outliers": len(outliers_mild),
            "num_extreme_outliers": len(outliers_extreme),
            "pct_mild_outliers": len(outliers_mild)/n*100,
            "pct_extreme_outliers": len(outliers_extreme)/n*100,
        }

        detailed_outliers[column] = {
            "mild_outliers": outliers_mild,
            "extreme_outliers": outliers_extreme
        }

    return results, detailed_outliers

# ---------------------------------------------------------
# 5. Transform and Recheck Outliers
# ---------------------------------------------------------

def transform_and_recheck_outliers(df_daily, columns):

    print("\nSTEP 1: LOG1P TRANSFORMATION")

    df_log = df_daily.copy()
    for col in columns:

        # Validate negative values
        if (df_log[col] < 0).any():
            print(f"{col} contains negative values. Skipping log1p")
            continue

        # Aplicar log1p
        df_log[f"{col}_log"] = np.log1p(df_log[col])
        print(f"Transformation log1p applied to {col}")

        # New transformed columns 
        new_cols = [f"{col}_log" for col in columns if f"{col}_log" in df_log.columns]

    print("\nSTEP 2: RECHECK OUTLIERS")
    outlier_results = checking_outliers(df_log, new_cols)

    return df_log, outlier_results


# ---------------------------------------------------------
# 5. Cleaning Data
# ---------------------------------------------------------

def remove_outliers_iqr(df_log, new_cols):
    

    df_daily_clean = df_log.copy()
    bounds = {}

    for col in new_cols:
        print(f"\nProcessing column: {col}")

        # Compute quartiles and IQR
        Q1 = df_log[col].quantile(0.25)
        Q3 = df_log[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        print(f"Q1: {Q1:.4f}")
        print(f"Q3: {Q3:.4f}")
        print(f"IQR: {IQR:.4f}")
        print(f"Lower bound: {lower:.4f}")
        print(f"Upper bound: {upper:.4f}")

        # Store for reporting
        bounds[col] = {
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_bound": lower,
            "upper_bound": upper
        }

        # Apply double filtering
        df_daily_clean = df_daily_clean[(df_daily_clean[col] >= lower) & (df_daily_clean[col] <= upper)]

    print("\nFinal dataset size after outlier removal:", len(df_daily_clean))

    return df_daily_clean, bounds



# ======================================================
# 6. Normality and plot scatter
# ======================================================

def check_normality_and_plot_scatter(df_daily_clean):

    results = {}

    cols = ["volume_log", "approval_days_log"]

    if not all(c in df_daily_clean.columns for c in cols):
        print("Some log columns are missing. Available columns:")
        print(df_daily_clean.columns)
        return results

    df_subset = df_daily_clean[cols].dropna()
    
    # 1. Normality tests
    for col in cols:
        data = df_subset[col]
        
        # D'Agostino test
        k2_stat, p_value_k2 = normaltest(data)
        #print(f"K² = {k2_stat}, p = {p_value_k2}")

        # Interpretation of D'Agostino test
        if p_value_k2 > 0.05:
            interpretation = "Approximately normal (p > 0.05)"
        else:
            interpretation = "Not normal (p < 0.05)"

        # Skewness
        skew_val = data.skew()
        #print(f"Skewness = {skew_val}")

        # Interpretation of skewness
        if abs(skew_val) < 0.5:
            skew_desc = "Almost symmetric"
        elif abs(skew_val) < 1:
            skew_desc = "Moderately skewed"
        else:
            skew_desc = "Highly skewed"

        # Save results
        results[col] = {
            "K² Statistic": k2_stat,
            "p-value": p_value_k2,
            "Skewness": skew_val,
            "Interpretation": interpretation,
            "Skew Description": skew_desc
        }
        
    return results