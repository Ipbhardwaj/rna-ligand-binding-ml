"""
Publication-Grade Machine Learning Benchmarking Engine (Publication-v2) - FROZEN
- Evaluates Random Forest, Logistic Regression, and XGBoost
- Compares 3 Feature Representations: Descriptors, ECFP4, Combined
- Leakage-Free Cross-Validation: In-fold Extreme Value Clipping, Imputation, Scaling, and GroupKFold
- Computes OOF ROC-AUC, PR-AUC, F1-Score, Precision, Recall, MCC, and Balanced Accuracy
- Exports Out-Of-Fold (OOF) predictions to results/oof_predictions/ for plotting/error analysis
- Saves environment metadata to results/model_metadata.json
"""

import os
import json
import logging
from datetime import datetime
import pandas as pd
import numpy as np

import sklearn
import xgboost
import rdkit

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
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

class ExtremeValueClipper(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn Transformer to clip extreme float overflows and replace infs in-fold."""
    def __init__(self, max_val=1e10):
        self.max_val = max_val

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = np.array(X, dtype=np.float64, copy=True)
        # Replace infs with nan for simple imputer to handle
        X_copy[np.isinf(X_copy)] = np.nan
        # Clip absurdly huge float values to avoid float32 casting overflow
        X_copy = np.clip(X_copy, -self.max_val, self.max_val)
        return X_copy

def load_feature_set(csv_path: str, target_col: str = "Binds_Successfully"):
    """Loads feature CSV, separates metadata/groups/target from numeric features."""
    df = pd.read_csv(csv_path)
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {csv_path}!")

    y = df[target_col].values
    
    # Verify and enforce real compound grouping for GroupKFold
    group_col = None
    for col in ["canonical_smiles", "Molecule_ChEMBL_ID", "Real_SMILES"]:
        if col in df.columns:
            group_col = col
            break

    if not group_col:
        raise ValueError(f"CRITICAL ERROR: No compound grouping column found in {csv_path}! GroupKFold cannot function.")

    groups = df[group_col].values
    logging.info(f"Loaded dataset: {csv_path} | Rows: {len(df)} | Grouping column: '{group_col}' ({len(np.unique(groups))} unique compounds)")

    # Exclude metadata / non-feature columns from X
    metadata_cols = [
        'Molecule_Name', 'Real_SMILES', 'canonical_smiles', 'inchikey', 
        'Molecule_ChEMBL_ID', 'Target_ChEMBL_ID', 'Assay_Type', 'Units', 
        'Binds_Successfully', 'Value_nM', 'Log_Affinity_nM'
    ]
    feature_cols = [c for c in df.columns if c not in metadata_cols]
    X = df[feature_cols].values

    return df, X, y, groups, feature_cols, group_col

def build_model_pipeline(model_name: str):
    """Creates a scikit-learn Pipeline ensuring in-fold preprocessing to prevent leakage."""
    clipper = ExtremeValueClipper(max_val=1e10)
    imputer = SimpleImputer(strategy="median")
    selector = VarianceThreshold(threshold=0.0) # Removes constant features in-fold
    scaler = StandardScaler()

    if model_name == "Random Forest":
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
        raise ValueError(f"Unknown model name: {model_name}")

def evaluate_representation(csv_path: str, feature_set_name: str, n_splits: int = 5):
    """Evaluates all models using GroupKFold cross-validation for a specific feature representation."""
    df, X, y, groups, feature_cols, group_col = load_feature_set(csv_path)
    
    n_unique_groups = len(np.unique(groups))
    actual_splits = min(n_splits, n_unique_groups)

    gkf = GroupKFold(n_splits=actual_splits)
    models = ["Random Forest", "Logistic Regression", "XGBoost"]
    results = []
    oof_predictions_dict = {}

    logging.info(f"--- Benchmarking Feature Set: {feature_set_name} ({X.shape[1]} features across {n_unique_groups} groups) ---")

    for model_name in models:
        oof_probs = np.zeros(len(y))
        oof_preds = np.zeros(len(y))

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            pipeline = build_model_pipeline(model_name)
            pipeline.fit(X_train, y_train)

            probs = pipeline.predict_proba(X_val)[:, 1]
            preds = pipeline.predict(X_val)

            oof_probs[val_idx] = probs
            oof_preds[val_idx] = preds

        # Store OOF probabilities for exporting
        sanitized_set_name = feature_set_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "and")
        sanitized_model_name = model_name.lower().replace(" ", "_")
        oof_key = f"{sanitized_set_name}_{sanitized_model_name}"
        oof_predictions_dict[f"{oof_key}_prob"] = oof_probs
        oof_predictions_dict[f"{oof_key}_pred"] = oof_preds

        # Compute all 7 evaluation metrics
        roc_auc = roc_auc_score(y, oof_probs)
        pr_auc = average_precision_score(y, oof_probs)
        f1 = f1_score(y, oof_preds)
        prec = precision_score(y, oof_preds, zero_division=0)
        rec = recall_score(y, oof_preds, zero_division=0)
        mcc = matthews_corrcoef(y, oof_preds)
        bal_acc = balanced_accuracy_score(y, oof_preds)

        results.append({
            "Feature_Set": feature_set_name,
            "Model": model_name,
            "ROC_AUC": round(roc_auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "MCC": round(mcc, 4),
            "Bal_Accuracy": round(bal_acc, 4),
            "F1_Score": round(f1, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "Total_Features": X.shape[1]
        })
        logging.info(f"  [{model_name}] ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | MCC: {mcc:.4f} | BalAcc: {bal_acc:.4f}")

    return results, df, oof_predictions_dict

def run_full_benchmark():
    """Runs full benchmark matrix across all 3 feature sets and exports summary results and OOF files."""
    data_dir = "data"
    results_dir = "results"
    oof_dir = os.path.join(results_dir, "oof_predictions")
    os.makedirs(oof_dir, exist_ok=True)

    feature_files = {
        "Descriptors Only": os.path.join(data_dir, "features_descriptors_only.csv"),
        "ECFP4 Fingerprints Only": os.path.join(data_dir, "features_ecfp4_only.csv"),
        "Combined Descriptors and ECFP4": os.path.join(data_dir, "features_combined_2d_ecfp4.csv")
    }

    all_benchmark_results = []
    master_oof_df = None

    for set_name, csv_path in feature_files.items():
        if os.path.exists(csv_path):
            res, df_feat, oof_preds_dict = evaluate_representation(csv_path, set_name)
            all_benchmark_results.extend(res)

            # Build Master Out-of-Fold (OOF) Prediction DataFrame
            if master_oof_df is None:
                metadata_cols = [c for c in ['Molecule_ChEMBL_ID', 'Target_ChEMBL_ID', 'Real_SMILES', 'canonical_smiles', 'Binds_Successfully'] if c in df_feat.columns]
                master_oof_df = df_feat[metadata_cols].copy()

            for col_name, pred_arr in oof_preds_dict.items():
                master_oof_df[col_name] = pred_arr
        else:
            logging.warning(f"File not found: {csv_path}. Skipping.")

    # Export Summary Table
    results_df = pd.DataFrame(all_benchmark_results)
    summary_csv = os.path.join(results_dir, "benchmark_summary_results.csv")
    results_df.to_csv(summary_csv, index=False)

    # Export Out-of-Fold Predictions File for ROC/PR plots
    oof_csv = os.path.join(oof_dir, "master_oof_predictions.csv")
    if master_oof_df is not None:
        master_oof_df.to_csv(oof_csv, index=False)

    # Save Model Metadata JSON
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "environment": {
            "scikit_learn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
            "rdkit_version": rdkit.__version__
        },
        "cv_strategy": {
            "type": "GroupKFold",
            "folds": 5,
            "grouping_column": "canonical_smiles / Molecule_ChEMBL_ID"
        },
        "outputs": {
            "summary_results": summary_csv,
            "oof_predictions": oof_csv
        }
    }
    metadata_json = os.path.join(results_dir, "model_metadata.json")
    with open(metadata_json, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "="*85)
    print("🏆 FINAL PUBLICATION BENCHMARK SUMMARY TABLE (GroupKFold)")
    print("="*85)
    print(results_df.to_string(index=False))
    print("="*85 + "\n")
    print(f"✅ Full benchmark summary saved to       : {summary_csv}")
    print(f"✅ Out-of-Fold (OOF) predictions saved to: {oof_csv}")
    print(f"✅ Model environment metadata saved to   : {metadata_json}")

if __name__ == "__main__":
    run_full_benchmark()