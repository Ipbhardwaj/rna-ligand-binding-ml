"""
Publication-Grade Leave-One-Target-Out (LOTO) Engine & Per-Target QA (Publication-v2)
- Evaluates model generalization on unseen RNA targets (LeaveOneGroupOut on Target_ChEMBL_ID)
- Evaluates DummyClassifier(strategy="uniform") for empirical chance baseline
- Saves true LOTO Out-Of-Fold predictions to results/oof_predictions/master_loto_oof_predictions.csv
- Exports exact per-target LOTO metrics to results/per_target_loto_breakdown.csv
"""

import os
import json
import logging
import pandas as pd
import numpy as np

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, 
    precision_score, recall_score, matthews_corrcoef, balanced_accuracy_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

from train_models import ExtremeValueClipper, load_feature_set

def build_loto_pipeline(model_name: str):
    """Creates scikit-learn pipeline for target-held-out validation."""
    clipper = ExtremeValueClipper(max_val=1e10)
    imputer = SimpleImputer(strategy="median")
    selector = VarianceThreshold(threshold=0.0)
    scaler = StandardScaler()

    if model_name == "Uniform Dummy":
        clf = DummyClassifier(strategy="uniform", random_state=42)
        return Pipeline([("imputer", imputer), ("classifier", clf)])

    elif model_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        return Pipeline([("clipper", clipper), ("imputer", imputer), ("selector", selector), ("classifier", clf)])
    
    elif model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000, random_state=42)
        return Pipeline([("clipper", clipper), ("imputer", imputer), ("selector", selector), ("scaler", scaler), ("classifier", clf)])
    
    elif model_name == "XGBoost":
        clf = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"
        )
        return Pipeline([("clipper", clipper), ("imputer", imputer), ("selector", selector), ("classifier", clf)])
    else:
        raise ValueError(f"Unknown model: {model_name}")

def compute_bootstrap_ci(y_true, y_probs, y_preds, n_bootstraps=1000, ci=95):
    """Computes 95% confidence intervals via non-parametric bootstrapping."""
    bootstrapped_rocs = []
    bootstrapped_mccs = []
    rng = np.random.RandomState(42)

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        bootstrapped_rocs.append(roc_auc_score(y_true[indices], y_probs[indices]))
        bootstrapped_mccs.append(matthews_corrcoef(y_true[indices], y_preds[indices]))

    lower_p = (100 - ci) / 2
    upper_p = 100 - lower_p
    
    roc_ci = (np.percentile(bootstrapped_rocs, lower_p), np.percentile(bootstrapped_rocs, upper_p))
    mcc_ci = (np.percentile(bootstrapped_mccs, lower_p), np.percentile(bootstrapped_mccs, upper_p))
    return roc_ci, mcc_ci

def evaluate_loto(csv_path: str, feature_set_name: str):
    """Evaluates Leave-One-Target-Out (LOTO) cross validation across RNA target families and captures true LOTO OOF predictions."""
    df, X, y, _, feature_cols, _ = load_feature_set(csv_path)

    if "Target_ChEMBL_ID" not in df.columns:
        raise ValueError(f"Target_ChEMBL_ID missing in {csv_path} for LOTO evaluation!")

    target_groups = df["Target_ChEMBL_ID"].values
    unique_targets = np.unique(target_groups)
    
    logo = LeaveOneGroupOut()
    models = ["Uniform Dummy", "Random Forest", "Logistic Regression", "XGBoost"]
    results = []
    
    # Store LOTO out-of-fold predictions
    loto_oof_df = df[['Molecule_ChEMBL_ID', 'Target_ChEMBL_ID', 'Real_SMILES', 'canonical_smiles', 'Binds_Successfully']].copy()

    logging.info(f"--- Running True LOTO Generalization on: {feature_set_name} ({len(unique_targets)} RNA targets) ---")

    for model_name in models:
        oof_probs = np.zeros(len(y))
        oof_preds = np.zeros(len(y))

        for fold, (train_idx, val_idx) in enumerate(logo.split(X, y, groups=target_groups)):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            pipeline = build_loto_pipeline(model_name)
            pipeline.fit(X_train, y_train)

            probs = pipeline.predict_proba(X_val)[:, 1]
            preds = pipeline.predict(X_val)

            oof_probs[val_idx] = probs
            oof_preds[val_idx] = preds

        sanitized_name = model_name.lower().replace(" ", "_")
        loto_oof_df[f"loto_{sanitized_name}_prob"] = oof_probs
        loto_oof_df[f"loto_{sanitized_name}_pred"] = oof_preds

        # Evaluation metrics
        roc_auc = roc_auc_score(y, oof_probs) if len(np.unique(oof_probs)) > 1 else 0.50
        pr_auc = average_precision_score(y, oof_probs) if len(np.unique(oof_probs)) > 1 else 0.50
        mcc = matthews_corrcoef(y, oof_preds)
        bal_acc = balanced_accuracy_score(y, oof_preds)
        
        roc_ci, mcc_ci = compute_bootstrap_ci(y, oof_probs, oof_preds)

        results.append({
            "Feature_Set": feature_set_name,
            "Model": model_name,
            "LOTO_ROC_AUC": round(roc_auc, 4),
            "ROC_AUC_95_CI": f"[{roc_ci[0]:.3f}, {roc_ci[1]:.3f}]",
            "LOTO_PR_AUC": round(pr_auc, 4),
            "LOTO_MCC": round(mcc, 4),
            "MCC_95_CI": f"[{mcc_ci[0]:.3f}, {mcc_ci[1]:.3f}]",
            "Bal_Accuracy": round(bal_acc, 4)
        })
        logging.info(f"  [{model_name}] LOTO ROC-AUC: {roc_auc:.4f} {results[-1]['ROC_AUC_95_CI']} | MCC: {mcc:.4f}")

    # Generate Per-Target LOTO Breakdown from true LOTO predictions for Logistic Regression
    per_target_rows = []
    lr_loto_probs = loto_oof_df["loto_logistic_regression_prob"].values
    lr_loto_preds = loto_oof_df["loto_logistic_regression_pred"].values

    for target_id in unique_targets:
        mask = (target_groups == target_id)
        target_y = y[mask]
        target_count = len(target_y)
        pos_count = int(target_y.sum())
        neg_count = target_count - pos_count

        t_probs = lr_loto_probs[mask]
        t_preds = lr_loto_preds[mask]

        if len(np.unique(target_y)) > 1:
            t_roc = roc_auc_score(target_y, t_probs)
            t_mcc = matthews_corrcoef(target_y, t_preds)
            roc_str = f"{t_roc:.4f}"
            mcc_str = f"{t_mcc:.4f}"
        else:
            roc_str = "Single Class"
            mcc_str = "Single Class"

        per_target_rows.append({
            "Target_ChEMBL_ID": target_id,
            "Total_Samples": target_count,
            "Active_Binds": pos_count,
            "Inactive": neg_count,
            "LOTO_ROC_AUC": roc_str,
            "LOTO_MCC": mcc_str
        })

    per_target_df = pd.DataFrame(per_target_rows)

    return results, loto_oof_df, per_target_df

def run_loto_benchmark():
    data_dir = "data"
    results_dir = "results"
    oof_dir = os.path.join(results_dir, "oof_predictions")
    os.makedirs(oof_dir, exist_ok=True)

    csv_path = os.path.join(data_dir, "features_combined_2d_ecfp4.csv")
    results, loto_oof_df, per_target_df = evaluate_loto(csv_path, "Combined Descriptors and ECFP4")

    # Export main LOTO summary
    results_df = pd.DataFrame(results)
    loto_csv = os.path.join(results_dir, "loto_benchmark_results.csv")
    results_df.to_csv(loto_csv, index=False)

    # Export True LOTO OOF predictions
    loto_oof_csv = os.path.join(oof_dir, "master_loto_oof_predictions.csv")
    loto_oof_df.to_csv(loto_oof_csv, index=False)

    # Export Per-Target LOTO Breakdown
    per_target_csv = os.path.join(results_dir, "per_target_loto_breakdown.csv")
    per_target_df.to_csv(per_target_csv, index=False)

    print("\n" + "="*85)
    print("🎯 TRUE LEAVE-ONE-TARGET-OUT (LOTO) GENERALIZATION SUMMARY")
    print("="*85)
    print(results_df.to_string(index=False))
    print("="*85 + "\n")

    print("="*75)
    print("📊 PER-TARGET LOTO PERFORMANCE BREAKDOWN (Logistic Regression)")
    print("="*75)
    print(per_target_df.to_string(index=False))
    print("="*75 + "\n")

    print(f"✅ LOTO summary saved to         : {loto_csv}")
    print(f"✅ True LOTO OOF predictions to  : {loto_oof_csv}")
    print(f"✅ Per-target breakdown saved to : {per_target_csv}")

if __name__ == "__main__":
    run_loto_benchmark()