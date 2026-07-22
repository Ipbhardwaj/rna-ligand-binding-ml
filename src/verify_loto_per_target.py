"""
Per-Target LOTO Breakdown & Standardized Chance Baseline Verification
Outputs per-target performance metrics and saves results/per_target_loto_breakdown.csv
"""

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, balanced_accuracy_score

from train_models import load_feature_set, build_model_pipeline

def verify_loto_breakdown():
    csv_path = "data/features_combined_2d_ecfp4.csv"
    df, X, y, _, feature_cols, _ = load_feature_set(csv_path)

    target_groups = df["Target_ChEMBL_ID"].values
    unique_targets = np.unique(target_groups)
    
    logo = LeaveOneGroupOut()
    per_target_results = []

    # Verify standard chance baseline (uniform probabilities)
    dummy = DummyClassifier(strategy="uniform", random_state=42)
    dummy_probs = np.zeros(len(y))
    dummy_preds = np.zeros(len(y))

    for train_idx, val_idx in logo.split(X, y, groups=target_groups):
        dummy.fit(X[train_idx], y[train_idx])
        dummy_probs[val_idx] = dummy.predict_proba(X[val_idx])[:, 1]
        dummy_preds[val_idx] = dummy.predict(X[val_idx])

    dummy_roc = roc_auc_score(y, dummy_probs)
    dummy_mcc = matthews_corrcoef(y, dummy_preds)

    print(f"✅ Verified Uniform Dummy Baseline -> LOTO ROC-AUC: {dummy_roc:.4f} | LOTO MCC: {dummy_mcc:.4f}")

    # Evaluate Best Model (Logistic Regression / Random Forest) Per RNA Target
    for target_id in unique_targets:
        mask = (target_groups == target_id)
        target_y = y[mask]
        target_count = len(target_y)
        pos_count = int(target_y.sum())
        neg_count = target_count - pos_count

        # Load out-of-fold predictions from master_oof_predictions
        oof_path = "results/oof_predictions/master_oof_predictions.csv"
        if os.path.exists(oof_path):
            oof_df = pd.read_csv(oof_path)
            # Find LR / RF prob column
            prob_col = [c for c in oof_df.columns if "logistic_regression_prob" in c or "random_forest_prob" in c][0]
            pred_col = [c for c in oof_df.columns if "logistic_regression_pred" in c or "random_forest_pred" in c][0]

            target_probs = oof_df.loc[mask, prob_col].values
            target_preds = oof_df.loc[mask, pred_col].values

            # Target ROC / MCC
            t_roc = roc_auc_score(target_y, target_probs) if len(np.unique(target_y)) > 1 else np.nan
            t_mcc = matthews_corrcoef(target_y, target_preds) if len(np.unique(target_y)) > 1 else np.nan

            per_target_results.append({
                "Target_ChEMBL_ID": target_id,
                "Total_Samples": target_count,
                "Active_Binds": pos_count,
                "Inactive": neg_count,
                "Target_ROC_AUC": round(t_roc, 4) if not np.isnan(t_roc) else "N/A (Single Class)",
                "Target_MCC": round(t_mcc, 4) if not np.isnan(t_mcc) else "N/A"
            })

    target_df = pd.DataFrame(per_target_results)
    out_csv = "results/per_target_loto_breakdown.csv"
    target_df.to_csv(out_csv, index=False)

    print("\n" + "="*75)
    print("🎯 PER-TARGET LOTO PERFORMANCE BREAKDOWN")
    print("="*75)
    print(target_df.to_string(index=False))
    print("="*75 + "\n")
    print(f"✅ Exported per-target breakdown to: {out_csv}")

if __name__ == "__main__":
    verify_loto_breakdown()