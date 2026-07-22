"""
Publication-Grade Feature Extraction & QC Module (Publication-v2) - FROZEN
- Uses modern rdFingerprintGenerator API (Direct Binary Morgan ECFP4, 1024 bits)
- Computes full suite of 200+ RDKit 2D physical descriptors + InChIKey generation
- Leakage-Aware Design: Retains raw NaNs for in-fold cross-validation imputation
- Portable Metadata: Saves relative paths in feature_metadata.json and manifest in feature_manifest.csv
- Advanced QC: Separates All-NaN vs Zero-Variance descriptors and logs function exceptions
"""

import os
import json
import logging
from datetime import datetime
from collections import defaultdict
import pandas as pd
import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors, inchi
from rdkit.Chem import rdFingerprintGenerator

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

def smiles_to_mol(smiles: str):
    """Converts SMILES string to RDKit Mol object safely."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None

def get_all_rdkit_2d_descriptors(mol, exception_tracker):
    """Dynamically calculates all 200+ RDKit 2D physical descriptors and logs exceptions."""
    if mol is None:
        return {name: np.nan for name, _ in Descriptors._descList}
    
    desc_dict = {}
    for name, func in Descriptors._descList:
        try:
            val = func(mol)
            desc_dict[name] = val
        except Exception as e:
            desc_dict[name] = np.nan
            exception_tracker[name] += 1
    return desc_dict

def extract_ecfp4_fingerprints(mols, n_bits=1024, radius=2):
    """Generates direct binary 1024-bit Morgan/ECFP4 fingerprint matrix."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp_list = []
    
    for mol in mols:
        if mol is None:
            fp_list.append(np.zeros(n_bits, dtype=int))
        else:
            fp_np = generator.GetFingerprintAsNumPy(mol)
            fp_list.append(fp_np)
            
    return np.array(fp_list)

def process_benchmark_dataset(input_csv: str, output_dir: str, remove_duplicates: bool = False):
    """Loads CSV, calculates features, performs QC, and exports modular CSVs & metadata."""
    logging.info(f"Loading raw benchmark data from: {input_csv}")
    df = pd.read_csv(input_csv)
    initial_count = len(df)
    
    # Flexible SMILES column detection
    candidate_cols = ['smiles', 'canonical_smiles', 'structure', 'smiles_string', 'compound_smiles']
    smiles_col = next((c for c in df.columns if any(cand in c.lower() for cand in candidate_cols)), None)

    if not smiles_col:
        logging.error(f"Available columns: {list(df.columns)}")
        raise ValueError("No SMILES column found in input CSV!")
        
    logging.info(f"Identified SMILES column: '{smiles_col}'")

    # Parse molecules
    df['mol'] = df[smiles_col].apply(smiles_to_mol)
    valid_mask = df['mol'].notna()
    invalid_count = int((~valid_mask).sum())
    
    if invalid_count > 0:
        logging.warning(f"Removing {invalid_count} unparseable SMILES entries.")
        df = df[valid_mask].reset_index(drop=True)

    # Canonicalize SMILES and generate InChIKeys
    df['canonical_smiles'] = df['mol'].apply(lambda m: Chem.MolToSmiles(m, canonical=True))
    df['inchikey'] = df['mol'].apply(lambda m: inchi.MolToInchiKey(m) if m else np.nan)

    duplicate_mask = df.duplicated(subset=['canonical_smiles'], keep='first')
    duplicate_count = int(duplicate_mask.sum())
    
    if remove_duplicates and duplicate_count > 0:
        logging.info(f"Removing {duplicate_count} duplicate chemical structures as configured.")
        df = df[~duplicate_mask].reset_index(drop=True)
    else:
        logging.info(f"Duplicate check: Found {duplicate_count} duplicate chemical structures (retained for target-assay context).")

    valid_count = len(df)

    # 1. Compute Full RDKit 2D Descriptor Suite
    logging.info("Calculating full 200+ RDKit 2D physical descriptor suite...")
    exception_tracker = defaultdict(int)
    desc_list = [get_all_rdkit_2d_descriptors(m, exception_tracker) for m in df['mol']]
    desc_df = pd.DataFrame(desc_list)

    if exception_tracker:
        logging.warning(f"Descriptor calculation exceptions encountered: {dict(exception_tracker)}")

    # Replace Inf values with NaN
    desc_df = desc_df.replace([np.inf, -np.inf], np.nan)
    missing_cells = int(desc_df.isna().sum().sum())
    
    # Advanced QC: Separate All-NaN vs Zero-Variance Descriptors
    all_nan_cols = [c for c in desc_df.columns if desc_df[c].isna().all()]
    non_nan_desc = desc_df.drop(columns=all_nan_cols)
    variances = non_nan_desc.var(numeric_only=True)
    zero_var_cols = list(variances[variances == 0].index)

    logging.info(f"Identified {len(all_nan_cols)} All-NaN descriptors and {len(zero_var_cols)} Zero-Variance descriptors.")

    # 2. Compute 1024-bit ECFP4 Fingerprints
    logging.info("Generating 1024-bit Morgan/ECFP4 binary fingerprints...")
    fp_matrix = extract_ecfp4_fingerprints(df['mol'].tolist(), n_bits=1024, radius=2)
    fp_cols = [f"ECFP4_{i}" for i in range(1024)]
    fp_df = pd.DataFrame(fp_matrix, columns=fp_cols)

    # Clean base dataframe
    base_df = df.drop(columns=['mol'])

    # Build 3 separate feature representations
    df_desc_only = pd.concat([base_df, desc_df], axis=1)
    df_ecfp_only = pd.concat([base_df, fp_df], axis=1)
    df_combined  = pd.concat([base_df, desc_df, fp_df], axis=1)

    os.makedirs(output_dir, exist_ok=True)
    
    path_desc = os.path.join(output_dir, "features_descriptors_only.csv")
    path_ecfp = os.path.join(output_dir, "features_ecfp4_only.csv")
    path_comb = os.path.join(output_dir, "features_combined_2d_ecfp4.csv")

    df_desc_only.to_csv(path_desc, index=False)
    df_ecfp_only.to_csv(path_ecfp, index=False)
    df_combined.to_csv(path_comb, index=False)

    # 3. Generate Feature Manifest
    manifest_rows = []
    for col in desc_df.columns:
        manifest_rows.append({
            "FeatureName": col, 
            "FeatureType": "2D Descriptor", 
            "Description": "RDKit 2D Physicochemical Property",
            "IsAllNaN": col in all_nan_cols,
            "IsZeroVariance": col in zero_var_cols
        })
    for col in fp_cols:
        manifest_rows.append({
            "FeatureName": col, 
            "FeatureType": "Morgan Fingerprint", 
            "Description": "ECFP4 Radius 2, 1024-bit binary vector",
            "IsAllNaN": False,
            "IsZeroVariance": False
        })
    
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(output_dir, "feature_manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)

    # 4. Save Portable Version Metadata JSON (Relative Paths)
    rel_path_desc = os.path.relpath(path_desc, start=os.getcwd()).replace("\\", "/")
    rel_path_ecfp = os.path.relpath(path_ecfp, start=os.getcwd()).replace("\\", "/")
    rel_path_comb = os.path.relpath(path_comb, start=os.getcwd()).replace("\\", "/")
    rel_manifest  = os.path.relpath(manifest_path, start=os.getcwd()).replace("\\", "/")

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "rdkit_version": rdkit.__version__,
        "dataset_qc": {
            "initial_records": initial_count,
            "valid_molecules": valid_count,
            "invalid_smiles": invalid_count,
            "duplicate_structures": duplicate_count,
            "duplicates_removed": remove_duplicates
        },
        "fingerprint": {
            "type": "Morgan / ECFP4",
            "radius": 2,
            "bits": 1024,
            "representation": "Binary Bit Vector"
        },
        "descriptors": {
            "total_computed": int(desc_df.shape[1]),
            "all_nan_count": len(all_nan_cols),
            "zero_variance_count": len(zero_var_cols),
            "exceptions_logged": dict(exception_tracker),
            "missing_cells_retained_for_cv": missing_cells
        },
        "exported_files": {
            "descriptors_only": rel_path_desc,
            "ecfp4_only": rel_path_ecfp,
            "combined": rel_path_comb,
            "manifest": rel_manifest
        }
    }
    
    metadata_path = os.path.join(output_dir, "feature_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Clean QC Summary
    print("\n" + "="*65)
    print("📊 FEATURE EXTRACTION & PIPELINE QUALITY CONTROL SUMMARY")
    print("="*65)
    print(f"  • RDKit Library Version       : {rdkit.__version__}")
    print(f"  • Total Initial Input Records : {initial_count}")
    print(f"  • Valid RDKit Molecules Parse : {valid_count}")
    print(f"  • Invalid / Unparseable SMILES: {invalid_count}")
    print(f"  • Duplicate Structures Found  : {duplicate_count} (Removed: {remove_duplicates})")
    print(f"  • Total RDKit 2D Descriptors  : {desc_df.shape[1]}")
    print(f"  • All-NaN Descriptors         : {len(all_nan_cols)}")
    print(f"  • Zero-Variance Descriptors   : {len(zero_var_cols)}")
    print(f"  • Raw Missing Cells (for CV)  : {missing_cells}")
    print(f"  • Morgan ECFP4 Fingerprint Bits: {fp_df.shape[1]}")
    print(f"  • Portable Metadata Exported  : {metadata_path}")
    print(f"  • Feature Manifest Exported   : {manifest_path}")
    print(f"  • Exported Feature Datasets:")
    print(f"      1. Descriptors Only : {rel_path_desc} ({df_desc_only.shape[0]} × {df_desc_only.shape[1]})")
    print(f"      2. ECFP4 Only       : {rel_path_ecfp} ({df_ecfp_only.shape[0]} × {df_ecfp_only.shape[1]})")
    print(f"      3. Combined Matrix  : {rel_path_comb} ({df_combined.shape[0]} × {df_combined.shape[1]})")
    print("="*65 + "\n")

if __name__ == "__main__":
    input_path = "data/curated_chembl_rna_with_smiles.csv"
    output_directory = "data"
    process_benchmark_dataset(input_path, output_directory, remove_duplicates=False)