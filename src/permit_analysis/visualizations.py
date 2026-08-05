import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# Prepare Data for Plotting
# ============================================================
def prepare_data_for_plotting(df_daily, df_permits=None):
    # ----Prepare daily data----
    df_daily = df_daily.copy()
    
    # Ensure Date column exists
    if 'Date' not in df_daily.columns:
        df_daily['Date'] = pd.to_datetime(df_daily[['Year', 'Month', 'Day']])
    
    # Standardize season to uppercase if it exists
    if 'season' in df_daily.columns:
        df_daily['season'] = df_daily['season'].str.upper()
    
    if df_permits is not None:
        df_permits = df_permits.copy()
        
        # Ensure Date column
        if 'Date' not in df_permits.columns:
            if 'application_date' in df_permits.columns:
                df_permits['Date'] = pd.to_datetime(df_permits['application_date'], errors='coerce')
            elif all(col in df_permits.columns for col in ['year', 'month']):
                df_permits['Date'] = pd.to_datetime(df_permits[['year', 'month']].assign(day=1))
        
        # Standardize season
        if 'season' in df_permits.columns:
            df_permits['season'] = df_permits['season'].str.upper()
    
    return df_daily, df_permits


# ============================================================
# EDA SECTION: Exploratory Data Analysis Plots
# ============================================================

def plot_eda_histograms(df_daily, df_permits, dataanalist):
    """
    EDA Histograms: Show skewness before and after normalization.
    
    Plots:
    1. Histogram of approval_days (raw data)    
    3. Histogram of volume (raw data)    
    5. Histogram of approval_days by Season (raw data)    
    7. Grid histograms of volume by season    
    """
    
   # 1. Histogram of approval_days (raw data)
    if df_permits is not None and 'approval_days' in df_permits.columns:
        valid_approvals = df_permits['approval_days']
        
        if len(valid_approvals) > 0:
                        
            plt.figure(figsize=(10, 6))
            sns.histplot(valid_approvals, kde=True, bins=50, color='steelblue')
            plt.xlim(0, 6000)
            plt.title(f"Histogram of approval_days "+ dataanalist+"\n", fontsize=14, fontweight='bold')
            plt.xlabel("Approval Days")
            plt.ylabel("Frequency")
            plt.axvline(valid_approvals.median(), color='red', linestyle='--', label=f'Median: {valid_approvals.median():.1f}')
            plt.axvline(valid_approvals.mean(), color='orange', linestyle='--', label=f'Mean: {valid_approvals.mean():.1f}')
            plt.legend()
            plt.tight_layout()
            plt.show()        
    # 3. Histogram of volume (raw data)
    if 'volume' in df_daily.columns:
        
        plt.figure(figsize=(10, 6))
        sns.histplot(df_daily['volume'], kde=True, bins=50, color='steelblue')
        plt.title(f"Histogram of Daily Volume "+dataanalist+"\n", fontsize=14, fontweight='bold')
        plt.xlabel("Daily Volume")
        plt.ylabel("Frequency")
        plt.axvline(df_daily['volume'].median(), color='red', linestyle='--', label=f'Median: {df_daily["volume"].median():.1f}')
        plt.axvline(df_daily['volume'].mean(), color='orange', linestyle='--', label=f'Mean: {df_daily["volume"].mean():.1f}')
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 5. Grid histograms of approval_days by season
    if df_permits is not None and 'approval_days' in df_permits.columns and 'season' in df_permits.columns:
        seasons = ["WINTER", "SPRING", "SUMMER", "FALL"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for ax, season in zip(axes.flat, seasons):
            season_data = df_permits[df_permits['season'] == season]['approval_days']
            if len(season_data) > 0:
                
                ax.hist(season_data, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
                ax.axvline(season_data.median(), color='red', linestyle='--', linewidth=2)
                ax.axvline(season_data.mean(), color='orange', linestyle='--', linewidth=2)
                ax.set_xlim(0, 6000)
                ax.set_title(f"{season} "+dataanalist, fontweight='bold')
                ax.set_xlabel("approval_days")
                ax.set_ylabel("Frequency")
                ax.grid(True, alpha=0.3)
        
        fig.suptitle("Histogram of approval_days by Season "+dataanalist, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

    # 7. Grid histograms of volume by season
    if 'volume' in df_daily.columns and 'season' in df_daily.columns:
        seasons = ["WINTER", "SPRING", "SUMMER", "FALL"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for ax, season in zip(axes.flat, seasons):
            season_data = df_daily[df_daily['season'] == season]['volume']
            if len(season_data) > 0:
                
                ax.hist(season_data, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
                ax.axvline(season_data.median(), color='red', linestyle='--', linewidth=2)
                ax.axvline(season_data.mean(), color='orange', linestyle='--', linewidth=2)
                ax.set_title(f"{season} "+dataanalist, fontweight='bold')
                ax.set_xlabel("Volume")
                ax.set_ylabel("Frequency")
                ax.grid(True, alpha=0.3)
        
        fig.suptitle("Histogram of Volume by Season "+dataanalist, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

def plot_eda_histogramsb(df_daily, df_permits, dataanalist):
    """
    EDA Histograms: Show skewness before and after normalization.
    
    Plots:
    1. Histogram of approval_days_log (clean data)    
    3. Histogram of volume_log (clean data)    
    5. Histogram of approval_days_log by Season (clean data)    
    7. Grid histograms of volume_log by season    
    """
    
   # 1. Histogram of approval_days_log (clean data)
    if df_daily is not None and 'approval_days_log' in df_daily.columns:
        valid_approvals = df_daily['approval_days_log']
        
        if len(valid_approvals) > 0:
                        
            plt.figure(figsize=(10, 6))
            sns.histplot(valid_approvals, kde=True, bins=50, color='steelblue')
            plt.title(f"Histogram of approval_days_log "+ dataanalist+"\n", fontsize=14, fontweight='bold')
            plt.xlabel("Approval Days log")
            plt.ylabel("Frequency")
            plt.axvline(valid_approvals.median(), color='red', linestyle='--', label=f'Median: {valid_approvals.median():.1f}')
            plt.axvline(valid_approvals.mean(), color='orange', linestyle='--', label=f'Mean: {valid_approvals.mean():.1f}')
            plt.legend()
            plt.tight_layout()
            plt.show()        
    # 3. Histogram of volume (clean data)
    if 'volume_log' in df_daily.columns:
        
        plt.figure(figsize=(10, 6))
        sns.histplot(df_daily['volume_log'], kde=True, bins=50, color='steelblue')
        plt.title(f"Histogram of Daily Volume log "+dataanalist+"\n", fontsize=14, fontweight='bold')
        plt.xlabel("Daily Volume log")
        plt.ylabel("Frequency")
        plt.axvline(df_daily['volume_log'].median(), color='red', linestyle='--', label=f'Median: {df_daily["volume_log"].median():.1f}')
        plt.axvline(df_daily['volume_log'].mean(), color='orange', linestyle='--', label=f'Mean: {df_daily["volume_log"].mean():.1f}')
        plt.legend()
        plt.tight_layout()
        plt.show()

    # 5. Grid histograms of approval_days_log by season
    if df_daily is not None and 'approval_days_log' in df_daily.columns and 'season' in df_daily.columns:
        seasons = ["WINTER", "SPRING", "SUMMER", "FALL"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for ax, season in zip(axes.flat, seasons):
            season_data = df_daily[df_daily['season'] == season]['approval_days_log']
            if len(season_data) > 0:
                
                ax.hist(season_data, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
                ax.axvline(season_data.median(), color='red', linestyle='--', linewidth=2)
                ax.axvline(season_data.mean(), color='orange', linestyle='--', linewidth=2)
                ax.set_title(f"{season} "+dataanalist, fontweight='bold')
                ax.set_xlabel("approval days log")
                ax.set_ylabel("Frequency")
                ax.grid(True, alpha=0.3)
        
        fig.suptitle("Histogram of approval_days by Season "+dataanalist, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

    # 7. Grid histograms of volume by season
    if 'volume_log' in df_daily.columns and 'season' in df_daily.columns:
        seasons = ["WINTER", "SPRING", "SUMMER", "FALL"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for ax, season in zip(axes.flat, seasons):
            season_data = df_daily[df_daily['season'] == season]['volume_log']
            if len(season_data) > 0:
                
                ax.hist(season_data, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
                ax.axvline(season_data.median(), color='red', linestyle='--', linewidth=2)
                ax.axvline(season_data.mean(), color='orange', linestyle='--', linewidth=2)
                ax.set_title(f"{season} "+dataanalist, fontweight='bold')
                ax.set_xlabel("Volume log")
                ax.set_ylabel("Frequency")
                ax.grid(True, alpha=0.3)
        
        fig.suptitle("Histogram of Volume by Season "+dataanalist, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

def plot_eda_boxplots(df_daily, df_permits, dataanalist):
    """
    EDA Boxplots: Show outliers and seasonal differences.
    
    Plots:
    7. Boxplot of approval_days by season (explain why mean is misleading)
    8. Boxplot of volume by season (show workload differences)
    """
    
    season_order = ["WINTER", "SPRING", "SUMMER", "FALL"]
    
    # 7. Boxplot of approval_days by season
    if df_daily is not None and 'approval_days' in df_daily.columns and 'season' in df_daily.columns:
        valid_data = df_daily
        
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=valid_data, x='season', y='approval_days', 
                    order=season_order, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
        plt.title("Boxplot: Approval Days by Season\n"+dataanalist, 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Season")
        plt.ylabel("Approval Days")
        
        # Add mean markers
        for i, season in enumerate(season_order):
            season_data = valid_data[valid_data['season'] == season]['approval_days']
            if len(season_data) > 0:
                mean_val = season_data.mean()
                plt.plot(i, mean_val, 'D', color='red', markersize=8, label='Mean' if i == 0 else '')
        
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # 8. Boxplot of volume by season
    if 'volume' in df_daily.columns and 'season' in df_daily.columns:
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df_daily, x='season', y='volume', 
                    order=season_order, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
        plt.title("Boxplot: Daily Volume by Season\n"+dataanalist, 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Season")
        plt.ylabel("Daily Volume")
        
        # Add mean markers
        for i, season in enumerate(season_order):
            season_data = df_daily[df_daily['season'] == season]['volume']
            if len(season_data) > 0:
                mean_val = season_data.mean()
                median_val = season_data.median()
                plt.plot(i, mean_val, 'D', color='red', markersize=8, label='Mean' if i == 0 else '')
        
        plt.legend()
        plt.tight_layout()
        plt.show()
def plot_eda_boxplotsb(df_daily, df_permits, dataanalist):
    """
    EDA Boxplots: Show outliers and seasonal differences.
    
    Plots:
    7. Boxplot of approval_days_log by season (explain why mean is misleading)
    8. Boxplot of volume by season (show workload differences)
    """
    
    season_order = ["WINTER", "SPRING", "SUMMER", "FALL"]
    
    # 7. Boxplot of approval_days_log by season
    if df_daily is not None and 'approval_days_log' in df_daily.columns and 'season' in df_daily.columns:
        valid_data = df_daily
        
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=valid_data, x='season', y='approval_days_log', 
                    order=season_order, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
        plt.title("Boxplot: Approval Days by Season\n"+dataanalist, 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Season")
        plt.ylabel("Approval Days log")
        
        # Add mean markers
        for i, season in enumerate(season_order):
            season_data = valid_data[valid_data['season'] == season]['approval_days_log']
            if len(season_data) > 0:
                mean_val = season_data.mean()
                plt.plot(i, mean_val, 'D', color='red', markersize=8, label='Mean' if i == 0 else '')
        
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    # 8. Boxplot of volume_log by season
    if 'volume_log' in df_daily.columns and 'season' in df_daily.columns:
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df_daily, x='season', y='volume_log', 
                    order=season_order, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
        plt.title("Boxplot: Daily volume log by Season\n"+dataanalist, 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Season")
        plt.ylabel("Daily volume log")
        
        # Add mean markers
        for i, season in enumerate(season_order):
            season_data = df_daily[df_daily['season'] == season]['volume_log']
            if len(season_data) > 0:
                mean_val = season_data.mean()
                median_val = season_data.median()
                plt.plot(i, mean_val, 'D', color='red', markersize=8, label='Mean' if i == 0 else '')
        
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_eda_scatterplots(df_daily, dataanalist):
    """
    EDA Scatterplots: Show relationship before and after transformation.
    
    Plots:
    9. Scatter plot of volume vs approval_days (daily)
    10. Scatter plot of log1p(volume) vs log1p(approval_days) (daily)
    """
    
    if 'volume' not in df_daily.columns or 'approval_days' not in df_daily.columns:
        print("Required columns (volume, approval_days) not found in df_daily")
        return
    
    valid_data = df_daily
    
    if len(valid_data) == 0:
        print("No valid data for scatterplot")
        return
    
    # 9. Scatter plot: volume vs approval_days (raw)
    plt.figure(figsize=(10, 6))
    plt.scatter(valid_data['volume'], valid_data['approval_days'], 
               alpha=1, s=30, color='steelblue')
    plt.title("Scatter Plot: Daily Volume vs Approval Days\n"+dataanalist, 
             fontsize=14, fontweight='bold')
    plt.xlabel("Daily Volume")
    plt.ylabel("Approval Days")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_eda_scatterplotsb(df_daily, dataanalist):
    """
    EDA Scatterplots: Show relationship before and after transformation.
    
    Plots:
    9. Scatter plot of volume vs approval_days_log (daily)
    10. Scatter plot of log1p(volume) vs log1p(approval_days_log) (daily)
    """
    
    if 'volume_log' not in df_daily.columns or 'approval_days_log' not in df_daily.columns:
        print("Required columns (volume_log, approval_days_log) not found in df_daily")
        return
    
    valid_data = df_daily
    
    if len(valid_data) == 0:
        print("No valid data for scatterplot")
        return
    
    # 9. Scatter plot: volume_log vs approval_days_log (raw)
    plt.figure(figsize=(10, 6))
    plt.scatter(valid_data['volume_log'], valid_data['approval_days_log'], 
               alpha=1, s=30, color='steelblue')
    plt.title("Scatter Plot: Daily Volume log vs Approval Days log\n"+dataanalist, 
             fontsize=14, fontweight='bold')
    plt.xlabel("Daily Volume log")
    plt.ylabel("Approval Days log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# ============================================================
# DATA VISUALIZATION SECTION: Hypothesis Testing Plots
# These support H1 and H2 with clean data
# ============================================================

def plot_timeseries(df_daily, df_permits, dataanalist):
    """
    Time Series Analysis.
    
    Plots:
    1. Line chart: Monthly total volume over time (seasonal patterns)
    2. Line chart: Monthly median approval days over time
    """    
    # 1. Monthly total volume over time
    if 'volume' in df_daily.columns:
        monthly_vol = df_daily.groupby(['Year', 'Month']).agg({'volume': 'sum'}).reset_index()
        monthly_vol['Date'] = pd.to_datetime(monthly_vol[['Year', 'Month']].assign(day=1))

        plt.figure(figsize=(14, 6))
        plt.plot(monthly_vol['Date'], monthly_vol['volume'], 
                linewidth=2, marker='o', markersize=5, color='steelblue')
        plt.title("Time Series: Monthly Total Volume\n"+dataanalist, 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Total Volume")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # 2. Monthly median approval days over time
    if df_permits is not None and 'approval_days' in df_permits.columns:
        if 'Year' in df_permits.columns and 'Month' in df_permits.columns:
            print("ENTRO 2")
            monthly_appr = df_permits.groupby(['Year', 'Month']).agg({'approval_days': 'mean'}).reset_index()
            monthly_appr['Date'] = pd.to_datetime(monthly_appr[['Year', 'Month']].assign(day=1))

            plt.figure(figsize=(14, 6))
            plt.plot(monthly_appr['Date'], monthly_appr['approval_days'], 
                    linewidth=2, marker='o', markersize=5, color='coral')
            plt.title("Time Series: Monthly Mean Approval Days\n"+dataanalist, 
                     fontsize=14, fontweight='bold')
            plt.xlabel("Date")
            plt.ylabel("Mean Approval Days")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()


def plot_hypothesis_scatterplots(df_dailyn,dataanalist):
    """
    Hypothesis Testing Scatterplots.
    
    Plots:
    3. Scatter plot: volume vs approval_days (daily)
    4. Scatter plot: log1p(volume) vs log1p(approval_days), colored by season,
       with regression line(s) - supports H1 and H2
    """    
    if 'volume' not in df_dailyn.columns or 'approval_days' not in df_dailyn.columns:
        print("Required columns (volume, approval_days) not found in df_daily")
        return
    
    valid_data = df_dailyn
    
    if len(valid_data) == 0:
        print("No valid data for scatterplot")
        return
    
    # 3. Scatter plot: volume vs approval_days
    plt.figure(figsize=(10, 6))
    if 'season' in valid_data.columns:
        sns.scatterplot(data=valid_data, x='volume', y='approval_days', 
                       hue='season', hue_order=["WINTER", "SPRING", "SUMMER", "FALL"],
                       alpha=1, s=50, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
    else:
        plt.scatter(valid_data['volume'], valid_data['approval_days'], 
                   alpha=1, s=50, color='steelblue')
    
    plt.title("Scatter Plot: Daily Volume vs Approval Days\n"+dataanalist, 
             fontsize=14, fontweight='bold')
    plt.xlabel("Daily Volume")
    plt.ylabel("Approval Days")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Season")
    plt.tight_layout()
    plt.show()

    # 4. Scatter plot: log1p transformations with regression by season
        
    plt.figure(figsize=(12, 7))
    
    if 'season' in valid_data.columns:
        # Scatter with season colors
        sns.scatterplot(data=valid_data, x='volume_log', y='approval_days_log', hue='season', hue_order=["WINTER", "SPRING", "SUMMER", "FALL"], alpha=1, s=50, palette={ "WINTER": "blue","SPRING": "green","SUMMER": "orange","FALL": "brown"})
        
        # Add one regression line per season
        for season, color in zip(["WINTER", "SPRING", "SUMMER", "FALL"], ['blue', 'green', 'orange', 'brown']):
            season_data = valid_data[valid_data['season'] == season]
            if len(season_data) > 10:
                sns.regplot(data=season_data, x='volume_log', y='approval_days_log',
                           scatter=False, color=color, line_kws={'linewidth': 2, 'linestyle': '--'})
    else:
        plt.scatter(valid_data['volume_log'], valid_data['approval_days_log'], 
                   alpha=0.6, s=50, color='steelblue')
        sns.regplot(data=valid_data, x='volume_log', y='approval_days_log',
                   scatter=False, color='black', line_kws={'linewidth': 2})
    
    plt.title("Scatter Plot: log1p(Volume) vs log1p(Approval Days) by Season\n"+dataanalist, 
             fontsize=14, fontweight='bold')
    plt.xlabel("log1p(Volume)")
    plt.ylabel("log1p(Approval Days)")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Season")
    plt.tight_layout()
    plt.show()

    # 5. Scatter plot: log1p transformations with regression by season (4 separate plots)

    if 'season' in valid_data.columns:
        seasons = ["WINTER", "SPRING", "SUMMER", "FALL"]
        colors = ['blue', 'green', 'orange', 'brown']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        axes = axes.flatten()
        
        for idx, (season, color) in enumerate(zip(seasons, colors)):
            ax = axes[idx]
            season_data = valid_data[valid_data['season'] == season]
            
            if len(season_data) > 10:
                # Scatter plot
                ax.scatter(season_data['volume_log'], season_data['approval_days_log'],
                        alpha=0.7, s=50, color=color, edgecolors='black', linewidth=0.5)
                
                # Calculate regression parameters
                x = season_data['volume_log'].values
                y = season_data['approval_days_log'].values
                
                # Remove any NaN values
                mask = ~np.isnan(x) & ~np.isnan(y)
                x_clean = x[mask]
                y_clean = y[mask]
                
                if len(x_clean) > 1:
                    # Linear regression: y = mx + b
                    slope, intercept = np.polyfit(x_clean, y_clean, 1)
                    
                    # R-squared
                    y_pred = slope * x_clean + intercept
                    ss_res = np.sum((y_clean - y_pred) ** 2)
                    ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
                    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                    
                    # Regression line
                    sns.regplot(data=season_data, x='volume_log', y='approval_days_log',
                            scatter=False, color=color, ax=ax,
                            line_kws={'linewidth': 2, 'linestyle': '--'})
                    
                    # Calculate Spearman correlation
                    corr = season_data[['volume_log', 'approval_days_log']].corr(method='spearman').iloc[0, 1]
                    
                    # Title with equation and statistics
                    ax.set_title(f"{season}\ny = {slope:.4f}x + {intercept:.4f}\n" +
                                f"R² = {r_squared:.4f} | Spearman r = {corr:.3f}", 
                                fontsize=11, fontweight='bold')
                    
                    # Add equation as text box in the plot
                    textstr = f'y = {slope:.4f}x + {intercept:.4f}\nR² = {r_squared:.4f}'
                    props = dict(boxstyle='round', facecolor=color, alpha=0.15)
                    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                        verticalalignment='top', bbox=props)
                else:
                    ax.set_title(f"{season}\nInsufficient data for regression", 
                                fontsize=11, fontweight='bold')
                
                ax.set_xlabel("log1p(Volume log)", fontsize=10)
                ax.set_ylabel("log1p(Approval Days log)", fontsize=10)
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'Insufficient data for {season}',
                    ha='center', va='center', transform=ax.transAxes)
                ax.set_title(season, fontsize=12, fontweight='bold')
        
        fig.suptitle("Scatter Plot: log1p(Volume) vs log1p(Approval Days) by Season\n" + dataanalist,
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.show()


def plot_correlations(df_dailyn,dataanalist):
    """
    Correlation Analysis by Season.
    
    Plots:
    5. Bar chart: Spearman correlation between volume & approval_days per season(4 bars: Winter, Spring, Summer, Fall) - supports H2
    """    
    if 'volume' not in df_dailyn.columns or 'approval_days' not in df_dailyn.columns:
        print("Both 'volume' and 'approval_days' must be in df_daily for correlation analysis")
        return
    
    if 'season' not in df_dailyn.columns:
        print("'season' column not found in df_daily")
        return
    
    valid_data = df_dailyn
    
    if len(valid_data) == 0:
        print("No valid data for correlation analysis")
        return
    
    # Calculate Spearman correlation by season
    season_order = ["WINTER", "SPRING", "SUMMER", "FALL"]
    correlations = []
    
    for season in season_order:
        season_data = valid_data[valid_data['season'] == season]
        if len(season_data) > 2:
            corr = season_data[['volume_log', 'approval_days_log']].corr(method='spearman').iloc[0, 1]
            correlations.append(corr)
        else:
            correlations.append(np.nan)
    
    # Bar chart
    plt.figure(figsize=(10, 6))
    colors = ['blue', 'green', 'orange', 'brown']  # Winter, Spring, Summer, Fall
    bars = plt.bar(season_order, correlations, color=colors, alpha=1, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.title("Spearman Correlation: Volume vs Approval Days by Season\n"+dataanalist, 
              fontsize=14, fontweight='bold')
    plt.ylabel("Correlation Coefficient")
    plt.xlabel("Season")
    plt.ylim(-1, 1)
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, corr in zip(bars, correlations):
        if not np.isnan(corr):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{corr:.3f}', ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_all_eda(df_daily, df_permits, dataanalist):
    """
    Generate ALL EDA plots to understand data quality and transformations.
    Call this on RAW data before cleaning.
    """        
    plot_eda_histograms(df_daily, df_permits, dataanalist)
    plot_eda_boxplots(df_daily, df_permits, dataanalist)
    plot_eda_scatterplots(df_daily, dataanalist)

def plot_all_edab(df_daily, df_permits, dataanalist):
    """
    Generate ALL EDA plots to understand data quality and transformations.
    Call this on RAW data before cleaning.
    """        
    plot_eda_histogramsb(df_daily, df_permits, dataanalist)
    plot_eda_boxplotsb(df_daily, df_permits, dataanalist)
    plot_eda_scatterplotsb(df_daily, dataanalist)

def plot_all_dataviz(df_dailyn, df_permitsn, dataanalist):
    """
    Generate all Data Visualization plots for hypothesis testing.
    Call this on CLEAN data after outlier removal.
    """    
    plot_timeseries(df_dailyn, df_permitsn, dataanalist)
    plot_hypothesis_scatterplots(df_dailyn, dataanalist)
    plot_correlations(df_dailyn,dataanalist)

# ============================================================
# DATA VISUALIZATION SECTION: Exploratory Data Analysis
# ============================================================

def plot_histograms(df_daily, df_permits, dataanalist):
    plot_eda_histograms(df_daily, df_permits, dataanalist)
def plot_histograms2(df_daily, df_permits, dataanalist):
    plot_eda_histogramsb(df_daily, df_permits, dataanalist)

def plot_boxplots(df_daily, df_permits, dataanalist):
    plot_eda_boxplots(df_daily, df_permits, dataanalist)
def plot_boxplotsb(df_daily, df_permits, dataanalist):
    plot_eda_boxplotsb(df_daily, df_permits, dataanalist)

def plot_scatterplots(df_daily, df_permits=None):
    if 'approval_days' in df_daily.columns:
        plot_eda_scatterplots(df_daily)
        plot_hypothesis_scatterplots(df_daily)

def Initial_graphs(df_daily, dataanalist):

    # Validate required columns
    required_cols = ["volume", "approval_days", "season"]
    missing = [c for c in required_cols if c not in df_daily.columns]

    # Bar chart of means by season approval_days
    season_order = ["WINTER", "SPRING", "SUMMER", "FALL"]

    season_means = (
        df_daily.groupby("season", observed=False)["approval_days"].mean()
        .reindex(season_order)
    )

    plt.figure(figsize=(8, 5))
    plt.bar(season_means.index, season_means.values, alpha=1, color = ['blue', 'green', 'orange', 'brown'])
    plt.title("Average approval days by Season\n"+dataanalist)
    plt.xlabel("Season")
    plt.ylabel("Average approval days")
    plt.tight_layout()
    plt.show()

    # Bar chart of means by season volume
    
    season_means = (
        df_daily.groupby("season", observed=False)["volume"].mean()
        .reindex(season_order)
    )

    plt.figure(figsize=(8, 5))
    plt.bar(season_means.index, season_means.values, alpha=1, color = ['blue', 'green', 'orange', 'brown'])
    plt.title("Average volume by Season\n"+dataanalist)
    plt.xlabel("Season")
    plt.ylabel("Average volume")
    plt.tight_layout()
    plt.show()

    return season_means