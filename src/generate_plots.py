"""
Publication Figure Generation Suite (Publication-v2) - FROZEN
Generates high-resolution PNG and vector-quality PDF figures for manuscript submission:
  - Fig 1: Out-of-Fold (OOF) ROC and Precision-Recall Curves (PDF + PNG)
  - Fig 2: Leave-One-Target-Out (LOTO) Unseen Target Generalization with 95% Bootstrap CIs
  - Fig 3: TreeSHAP Feature Importance (Bar Chart & Native Beeswarm Summary Plot)
Outputs saved to: results/figures/
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.metrics import roc_curve, precision_recall_curve, auc

# Configure Matplotlib publication defaults
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

def sanitize_col_name(name: str) -> str:
    """Helper to flexibly find probability columns in master_oof_predictions.csv."""
    return re.sub(r'[^a-zA-Z0-9]', '', name).lower()

def generate_roc_pr_plots():
    """Generates 2-panel ROC and PR curves for Combined Feature Representation."""
    oof_path = "results/oof_predictions/master_oof_predictions.csv"
    if not os.path.exists(oof_path):
        print(f"Skipping ROC/PR plot: {oof_path} not found.")
        return

    df = pd.read_csv(oof_path)
    y_true = df["Binds_Successfully"].values

    # Flexible probability column lookup
    prob_cols = [c for c in df.columns if c.endswith("_prob")]
    
    # Map models dynamically
    model_col_map = {}
    for col in prob_cols:
        if "random_forest" in col:
            model_col_map["Random Forest"] = col
        elif "logistic_regression" in col:
            model_col_map["Logistic Regression"] = col
        elif "xgboost" in col:
            model_col_map["XGBoost"] = col

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"Random Forest": "#2b5c8f", "Logistic Regression": "#d95f02", "XGBoost": "#7570b3"}

    # Panel A: ROC Curves
    for model_name, prob_col in model_col_map.items():
        probs = df[prob_col].values
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})", color=colors.get(model_name, '#333333'), lw=2)

    axes[0].plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Baseline')
    axes[0].set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    axes[0].set_title('A) Out-of-Fold ROC Curves (GroupKFold)', fontsize=13, fontweight='bold')
    axes[0].legend(loc='lower right', frameon=True)

    # Panel B: PR Curves
    for model_name, prob_col in model_col_map.items():
        probs = df[prob_col].values
        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_auc = auc(rec, prec)
        axes[1].plot(rec, prec, label=f"{model_name} (PR-AUC = {pr_auc:.3f})", color=colors.get(model_name, '#333333'), lw=2)

    axes[1].set_xlabel('Recall', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Precision', fontsize=12, fontweight='bold')
    axes[1].set_title('B) Out-of-Fold Precision-Recall Curves', fontsize=13, fontweight='bold')
    axes[1].legend(loc='lower left', frameon=True)

    plt.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    
    # Save both PNG and vector PDF formats
    fig_png = "results/figures/fig1_roc_pr_curves.png"
    fig_pdf = "results/figures/fig1_roc_pr_curves.pdf"
    plt.savefig(fig_png, dpi=300)
    plt.savefig(fig_pdf)
    plt.close()
    print(f"✅ Exported Figure 1: {fig_png} and {fig_pdf}")

def parse_ci(ci_str: str):
    """Parses confidence interval string like '[0.750, 0.867]' into numeric (lower, upper)."""
    clean_str = ci_str.replace('[', '').replace(']', '')
    parts = [float(x.strip()) for x in clean_str.split(',')]
    return parts[0], parts[1]

def generate_loto_plot():
    """Generates bar chart comparing LOTO metrics with 95% Bootstrap Confidence Intervals."""
    loto_path = "results/loto_benchmark_results.csv"
    if not os.path.exists(loto_path):
        print(f"Skipping LOTO plot: {loto_path} not found.")
        return

    df = pd.read_csv(loto_path)
    
    # Compute error bar vectors
    roc_errors = []
    mcc_errors = []

    for _, row in df.iterrows():
        roc_val = row["LOTO_ROC_AUC"]
        r_low, r_high = parse_ci(row["ROC_AUC_95_CI"])
        roc_errors.append([roc_val - r_low, r_high - roc_val])

        mcc_val = row["LOTO_MCC"]
        m_low, m_high = parse_ci(row["MCC_95_CI"])
        mcc_errors.append([mcc_val - m_low, m_high - mcc_val])

    roc_err_np = np.array(roc_errors).T
    mcc_err_np = np.array(mcc_errors).T

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(df))
    width = 0.35

    rects1 = ax.bar(x - width/2, df["LOTO_ROC_AUC"], width, yerr=roc_err_np, capsize=4, label='LOTO ROC-AUC (95% CI)', color='#2b5c8f')
    rects2 = ax.bar(x + width/2, df["LOTO_MCC"], width, yerr=mcc_err_np, capsize=4, label='LOTO MCC (95% CI)', color='#e7298a')

    ax.set_ylabel('Performance Score', fontsize=12, fontweight='bold')
    ax.set_title('Unseen Target Generalization (Leave-One-Target-Out Cross-Validation)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', frameon=True)
    ax.set_ylim(-0.6, 1.05)

    plt.tight_layout()
    fig_png = "results/figures/fig2_loto_generalization.png"
    fig_pdf = "results/figures/fig2_loto_generalization.pdf"
    plt.savefig(fig_png, dpi=300)
    plt.savefig(fig_pdf)
    plt.close()
    print(f"✅ Exported Figure 2: {fig_png} and {fig_pdf}")

def generate_shap_plot():
    """Generates horizontal bar chart of top 15 SHAP features."""
    shap_path = "results/feature_importance_shap.csv"
    if not os.path.exists(shap_path):
        print(f"Skipping SHAP plot: {shap_path} not found.")
        return

    df = pd.read_csv(shap_path).head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(df["Feature"], df["Mean_Absolute_SHAP"], color='#1b9e77', height=0.65)

    ax.set_xlabel('Mean Absolute SHAP Value (Impact on Model Prediction)', fontsize=12, fontweight='bold')
    ax.set_title('Top 15 Physicochemical Predictors of RNA Binding (TreeSHAP)', fontsize=13, fontweight='bold')
    
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f'{w:.4f}', xy=(w, bar.get_y() + bar.get_height()/2),
                    xytext=(5, 0), textcoords="offset points", ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fig_png = "results/figures/fig3_shap_top_features.png"
    fig_pdf = "results/figures/fig3_shap_top_features.pdf"
    plt.savefig(fig_png, dpi=300)
    plt.savefig(fig_pdf)
    plt.close()
    print(f"✅ Exported Figure 3: {fig_png} and {fig_pdf}")

if __name__ == "__main__":
    generate_roc_pr_plots()
    generate_loto_plot()
    generate_shap_plot()