import os
import io
import sys
import pprint
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from scipy import stats
from scipy.stats import spearmanr

from permit_analysis import (
    load_daily_and_permit_data,
    analyze_missing_values,
    analyze_duplicated_inconsistencies_values,
    descriptive_statistics,
    Initial_graphs,
    checking_outliers,
    transform_and_recheck_outliers,
    remove_outliers_iqr,
    check_normality_and_plot_scatter,
    plot_all_eda,
    plot_all_edab,
    plot_all_dataviz,
    run_daily_model_pipeline,
    run_seasonal_model_pipeline,
)


def main():
    # --- Prepare capture of prints ---
    buffer = io.StringIO()
    sys.stdout = buffer  # Redirect every print() to the buffer

    plt.ion()  # Interactive mode

    # === Create images folder ===
    img_dir = os.path.join(os.getcwd(), "analysis_plots")
    os.makedirs(img_dir, exist_ok=True)
    saved_images = []
    plot_counter = 0

    # === Graphs Hook ===
    original_show = plt.show

    def custom_show(*args, **kwargs):
        """Intercepts plt.show(), save the figure and shows it."""
        nonlocal plot_counter
        fig = plt.gcf()
        plot_counter += 1
        filename = f"plot_{plot_counter:03d}.png"
        filepath = os.path.join(img_dir, filename)
        fig.savefig(filepath, dpi=120, bbox_inches="tight")
        saved_images.append(filename)
        original_show(*args, **kwargs)


    plt.show = custom_show  # Temporarily replaces plt.show

    # === PERMIT ANALYSIS ===
    print("="*70)
    print(" "*20 + "PERMIT ANALYSIS")
    print("="*70)

    # === STEP 1: Load data ===
    print("\n" + "="*70)
    print("[STEP 1] LOADING DATA")
    print("="*70)
    try:
        df_daily, df_permits = load_daily_and_permit_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.stdout = sys.__stdout__
        return

    print(f"Daily data loaded: {len(df_daily)} rows, {len(df_daily.columns)} columns")
    print(f"Permits data loaded: {len(df_permits) if df_permits is not None else 0} rows")

    print(f"\nDaily data columns: {list(df_daily.columns)}")
    if df_permits is not None:
        print(f"Permits data columns: {list(df_permits.columns)}")

    # === STEP: EDA Grafics===
    dataanalist = "(raw data)"
    plot_all_eda(df_daily, df_permits, dataanalist)
    

    # === STEP 2: Missing values ===
    print("\n" + "="*70)
    print("[STEP 2] MISSING VALUES ANALYSIS")
    print("="*70)
    missing_results = analyze_missing_values(df_daily, df_permits)

    def get_items(obj):
        if hasattr(obj, "items"):
            return obj.items()
        elif hasattr(obj, "to_dict"):
            return obj.to_dict().items()
        elif hasattr(obj, "__iter__"):
            return enumerate(obj)
        else:
            return []

    def get_values(obj):
        if hasattr(obj, "values"):
            vals = obj.values
            if callable(vals):
                vals = vals()
            return vals
        elif hasattr(obj, "__iter__"):
            return list(obj)
        else:
            return []

    permit_missing = missing_results.get("permit_missing_percentage")
    if permit_missing is not None:
        print("\nMissing values in PERMITS data:")
        for col, pct in get_items(permit_missing):
            if pct > 0:
                print(f"    {col}: {pct:.2f}%")

    daily_missing = missing_results.get("daily_missing_percentage")
    if daily_missing is not None:
        for col, pct in get_items(daily_missing):
            if pct > 0:
                print(f"    {col}: {pct:.2f}%")

    # === STEP 3: Duplicates & inconsistencies ===
    print("\n" + "="*70)
    print("[STEP 3] DUPLICATES & INCONSISTENCIES")
    print("="*70)
    df_permits_clean = None
    if missing_results.get("df_permits_clean") is not None:
        df_permits_clean = analyze_duplicated_inconsistencies_values(
            df_daily, missing_results["df_permits_clean"]
        )
        print(f"Clean permits data: {len(df_permits_clean)} rows")

    # === STEP 4: Descriptive statistics ===
    print("\n" + "="*70)
    print("[STEP 4] DESCRIPTIVE STATISTICS")
    print("="*70)
    summary_stats  = descriptive_statistics(df_daily)    

    # === STEP: Initial graphs ===
    
    Initial_graphs(df_daily, dataanalist)
    

    # === STEP 5: Outliers ===
    print("\n" + "="*70)
    print("[STEP 5] OUTLIER DETECTION (IQR METHOD)")
    print("="*70)
    cols = ['volume', 'approval_days']
    outlier_summary, _ = checking_outliers(df_daily, cols)
    

    # === STEP 6: Transform and recheck ===
    print("\n" + "="*70)
    print("\n[STEP 6] LOG TRANSFORMATION")
    print("="*70)
    df_log, _ = transform_and_recheck_outliers(df_daily, cols)

    # === STEP 7: Remove outliers ===
    print("\n" + "="*70)
    print("\n[STEP 7] REMOVE OUTLIERS")
    print("="*70)
    transformed_cols = [f"{c}_log" for c in cols]
    df_daily_clean, bounds = remove_outliers_iqr(df_log, transformed_cols)
    removed = len(df_daily) - len(df_daily_clean)
    pct_removed = (removed / len(df_daily)) * 100
    print(f"Removed {removed} rows ({pct_removed:.2f}%)")

    # === STEP: Visualization ===
    dataanalist = "(clean data)"
    #print("TESTEO", file=sys.__stdout__)
    #print(df_daily, file=sys.__stdout__)
    #print(df_daily_clean, file=sys.__stdout__)
    #print(df_permits, file=sys.__stdout__)
    #print(df_permits_clean, file=sys.__stdout__)
    plot_all_edab(df_daily_clean, df_permits_clean, dataanalist)
    plot_all_dataviz(df_daily_clean, df_permits_clean, dataanalist)
     
    # === STEP 8: Normality tests ===
    print("\n" + "="*70)
    print("\n[STEP 8] NORMALITY TESTS (CLEAN DATA)")
    print("="*70)
    normality_results = check_normality_and_plot_scatter(df_daily_clean)

    print("\nNormality Test Summary:")
    for var, res in normality_results.items():
        print(f"\n{var.upper()}")
        for k, v in res.items():
            print(f"  {k}: {v}")

    # === STEP 9: CORRELATION ===
    print("\n" + "="*70)
    print("\n[STEP 9] H1: CORRELATION (CLEAN DATA)")
    print("="*70)


    # HYPOTHESIS 1

    r_spearman_h1, p_spearman_h1 = spearmanr(df_daily_clean['volume_log'], df_daily_clean['approval_days_log'])
    print(f"Spearman correlation: r = {r_spearman_h1:6.4f}, p = {p_spearman_h1:.6f} " f"{'***' if p_spearman_h1 < 0.001 else '**' if p_spearman_h1 < 0.01 else '*' if p_spearman_h1 < 0.05 else 'ns'}")
    print(f"\n--- HYPOTHESIS 1 DECISION ---")
    if p_spearman_h1 < 0.05 and p_spearman_h1 > 0:
        print("REJECT H₁₀: Significant positive relationship exists")
        print(f"Evidence: rh0 = {r_spearman_h1:.4f}, p = {p_spearman_h1:.6f}, p < 0.05")
        print("Conclusion: Higher application volumes are associated with longer approval times")
    elif p_spearman_h1 > -0.05 and p_spearman_h1 < 0:
        print("REJECT H₁₀: Significant negative relationship exists")
        print(f"Evidence: rh0 = {r_spearman_h1:.4f}, p = {p_spearman_h1:.6f}, p < 0.05")
        print("Conclusion: Higher application volumes are associated with shorter approval times")
    else:
        print("FAIL TO REJECT H₁₀: No significant relationship found")

    # === STEP 10: CORRELATION ===
    print("\n" + "="*70)
    print("\n[STEP 10] H2: CORRELATION (CLEAN DATA)")
    print("="*70)

    # HYPOTHESIS 2
    
    results = {}
    for season_name, group in df_daily_clean.groupby('season'):
        rho, pval = stats.spearmanr(group['volume_log'], group['approval_days_log'])
        results[season_name] = (rho, pval)

        print(f"Season: {season_name}")
        print(f"Spearman rho = {rho:.4f}, p = {pval}")
        if pval < 0.05:
            print("There is a significant relationship")
        else:
            print("There is not significant relationship")
        print()

    # === FINAL SUMMARY ===
    print("\n" + "="*70)
    print("FINAL SUMMARY REPORT")
    print("="*70)
    print(f"Original Data: {len(df_daily)} rows")
    print(f"Clean Data: {len(df_daily_clean)} rows")
    print(f"Removed: {removed} ({pct_removed:.2f}%)")

    # === GLOBAL MODEL ===
    print("\n" + "="*70)
    print("GLOBAL MODEL")
    print("="*70)
    globalmodel = run_daily_model_pipeline(df_daily_clean)
    seasonalmodel = run_seasonal_model_pipeline(df_daily_clean)

    # --- Restore stdout and plt.show ---
    sys.stdout = sys.__stdout__
    plt.show = original_show

    # === Create HTML Report ===  #print(df_daily_clean, file=sys.__stdout__)
    report_content = buffer.getvalue()
    html = f"""
    <html>
    <head>
        <title>Permit Analysis Report</title>
        <meta charset="utf-8">
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; margin: 20px; }}
            h1, h2 {{ color: #003366; }}
            pre {{
                background: #f4f4f4;
                padding: 10px;
                border-radius: 5px;
                white-space: pre-wrap;
                border: 1px solid #ccc;
            }}
            img {{
                max-width: 95%;
                margin: 15px auto;
                display: block;
                border: 1px solid #ccc;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }}
            .summary {{ border: 1px solid #ccc; padding: 10px; border-radius: 5px; }}
            .timestamp {{ color: gray; font-size: 0.9em; }}
        </style>
    </head>
    <body>
        <h1>Permit Analysis Report</h1>
        <p class="timestamp">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <div class="summary">
            <h2>Summary</h2>
            <p>Original rows: {len(df_daily)}<br>
               Clean rows: {len(df_daily_clean)}<br>
               Removed: {removed} ({pct_removed:.2f}%)</p>
        </div>

        <h2>Detailed Log</h2>
        <pre>{report_content}</pre>

        <h2>Generated Figures</h2>
    """

    for img in saved_images:
        html += f'<img src="analysis_plots/{img}" alt="{img}">\n'

    html += """
    </body>
    </html>
    """

    output_path = os.path.join(os.getcwd(), "analysis_report.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nReport saved to: {output_path}")
    print(f"{len(saved_images)} figures saved to: {img_dir}")
    plt.close('all')
    input("\nPress Enter to close all plots and exit...")
    


if __name__ == "__main__":
    main()
