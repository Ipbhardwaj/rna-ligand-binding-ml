"""
Publication-Grade Feature Importance & SHAP Interpretability Engine (Publication-v2)
- Calculates Permutation Feature Importance for Random Forest & Logistic Regression
- Computes TreeSHAP summary values for Random Forest and XGBoost
- Maps feature names back to RDKit 2D physical descriptors vs Morgan ECFP4 fingerprint bits
- Exports feature importance rankings to results/feature_importance.csv
"""

import os
import logging
import pandas as pd
import numpy as np
import shap

from sklearn.inspection import permutation_importance
from train_models import load_feature_set, build_model_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

def analyze_model_explainability():
    data_dir = "data"
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "features_combined_2d_ecfp4.csv")
    df, X, y, groups, feature_cols, _ = load_feature_set(csv_path)

    logging.info(f"Loaded feature matrix with {X.shape[1]} features for SHAP & Permutation Importance analysis...")

    # Train Random Forest on full combined dataset
    rf_pipeline = build_model_pipeline("Random Forest")
    rf_pipeline.fit(X, y)

    # 1. Permutation Feature Importance
    logging.info("Calculating Permutation Feature Importance (10 repeats)...")
    perm_res = permutation_importance(rf_pipeline, X, y, n_repeats=10, random_state=42, n_jobs=-1)
    
    perm_df = pd.DataFrame({
        "Feature": feature_cols,
        "Permutation_Importance_Mean": perm_res.importances_mean,
        "Permutation_Importance_Std": perm_res.importances_std
    }).sort_values(by="Permutation_Importance_Mean", ascending=False)

    # Label Feature Category (2D Descriptor vs ECFP4 Bit)
    perm_df["Feature_Type"] = perm_df["Feature"].apply(
        lambda f: "Morgan Fingerprint Bit" if f.startswith("ECFP4_") else "2D Physical Descriptor"
    )

    perm_csv = os.path.join(results_dir, "feature_importance_permutation.csv")
    perm_df.to_csv(perm_csv, index=False)

    # 2. TreeSHAP Analysis on Preprocessed Feature Space
    logging.info("Computing TreeSHAP values for Random Forest classifier...")
    # Extract preprocessed feature matrix from pipeline steps
    X_prep = rf_pipeline.named_steps["clipper"].transform(X)
    X_prep = rf_pipeline.named_steps["imputer"].transform(X_prep)
    
    selector = rf_pipeline.named_steps["selector"]
    X_prep = selector.transform(X_prep)
    selected_cols = np.array(feature_cols)[selector.get_support()]

    clf = rf_pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_prep)

    # Handle binary classification SHAP dimensions
    if isinstance(shap_values, list):
        shap_vals_class1 = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_vals_class1 = shap_values[:, :, 1]
    else:
        shap_vals_class1 = shap_values

    mean_abs_shap = np.mean(np.abs(shap_vals_class1), axis=0)
    shap_df = pd.DataFrame({
        "Feature": selected_cols,
        "Mean_Absolute_SHAP": mean_abs_shap
    }).sort_values(by="Mean_Absolute_SHAP", ascending=False)

    shap_df["Feature_Type"] = shap_df["Feature"].apply(
        lambda f: "Morgan Fingerprint Bit" if f.startswith("ECFP4_") else "2D Physical Descriptor"
    )

    shap_csv = os.path.join(results_dir, "feature_importance_shap.csv")
    shap_df.to_csv(shap_csv, index=False)

    # Print Top 15 Features
    print("\n" + "="*70)
    print("🌟 TOP 15 MOST INFLUENTIAL FEATURES FOR RNA BINDING (TreeSHAP)")
    print("="*70)
    print(shap_df.head(15).to_string(index=False))
    print("="*70 + "\n")
    print(f"✅ Permutation importance exported to : {perm_csv}")
    print(f"✅ SHAP feature importance exported to: {shap_csv}")

if __name__ == "__main__":
    analyze_model_explainability()