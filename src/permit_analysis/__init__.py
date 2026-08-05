# __init__.py

# Load Data
from .load_data import (
    load_daily_and_permit_data
)

# Understand Data
from .understand_data import (
    analyze_missing_values,
    analyze_duplicated_inconsistencies_values,
    descriptive_statistics,    
    checking_outliers,
    transform_and_recheck_outliers,
    remove_outliers_iqr,
    check_normality_and_plot_scatter
)

# Visualizations - EDA
from .visualizations import (
    plot_eda_histograms,
    plot_eda_boxplots,
    plot_eda_scatterplots,
    plot_all_eda,
    plot_all_edab,
    plot_timeseries,
    plot_hypothesis_scatterplots,
    plot_correlations,
    plot_all_dataviz,
    # Backward compatibility
    plot_histograms,
    plot_boxplots,
    Initial_graphs,
    plot_scatterplots
)

from .regression_daily import (
    run_daily_model_pipeline,
    run_seasonal_model_pipeline,
)

__all__ = [
    # load_data.py
    "load_daily_and_permit_data",

    # understand_data.py
    "analyze_missing_values",
    "analyze_duplicated_inconsistencies_values",
    "descriptive_statistics",
    "checking_outliers",
    "transform_and_recheck_outliers",
    "remove_outliers_iqr",
    "check_normality_and_plot_scatter",

    # visualizations.py - EDA
    "plot_eda_histograms",
    "plot_eda_boxplots",
    "plot_eda_scatterplots",
    "Initial_graphs",
    "plot_all_eda",
    "plot_all_edab",
    
    # visualizations.py - Data Viz
    "plot_timeseries",
    "plot_hypothesis_scatterplots",
    "plot_correlations",
    "plot_all_dataviz",
    
    # Backward compatibility
    "plot_histograms",
    "plot_boxplots",
    "plot_scatterplots",

    # regression_daily
    "run_daily_model_pipeline",
    "run_seasonal_model_pipeline",
]