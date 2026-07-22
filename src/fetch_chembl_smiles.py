"""
Robust ChEMBL + PubChem SMILES Retrieval Engine (Publication-v2)
Retrieves canonical SMILES for all 217 curated ChEMBL IDs using direct endpoint lookups.
Outputs: data/curated_chembl_rna_with_smiles.csv
"""

import os
import logging
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

def fetch_smiles_single(chembl_id: str) -> str:
    """Queries ChEMBL API directly for a single Molecule ChEMBL ID."""
    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json"
    try:
        res = requests.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            structs = data.get('molecule_structures')
            if structs and 'canonical_smiles' in structs:
                return structs['canonical_smiles']
    except Exception:
        pass
    
    # Fallback to PubChem API by ChEMBL ID
    try:
        pubchem_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{chembl_id}/property/CanonicalSMILES/JSON"
        res = requests.get(pubchem_url, timeout=10)
        if res.status_code == 200:
            props = res.json().get('PropertyTable', {}).get('Properties', [])
            if props and 'CanonicalSMILES' in props[0]:
                return props[0]['CanonicalSMILES']
    except Exception:
        pass

    return None

def hydrate_chembl_dataset(input_csv: str, output_csv: str):
    logging.info(f"Loading curated dataset: {input_csv}")
    df = pd.read_csv(input_csv)
    
    unique_ids = df['Molecule_ChEMBL_ID'].unique().tolist()
    logging.info(f"Found {len(unique_ids)} unique ChEMBL molecule IDs. Retrieving SMILES...")

    smiles_map = {}
    for idx, chembl_id in enumerate(unique_ids, 1):
        smi = fetch_smiles_single(chembl_id)
        smiles_map[chembl_id] = smi
        if idx % 25 == 0 or idx == len(unique_ids):
            found_so_far = sum(1 for v in smiles_map.values() if v)
            logging.info(f"Progress: {idx}/{len(unique_ids)} processed. SMILES found: {found_so_far}")

    df['Real_SMILES'] = df['Molecule_ChEMBL_ID'].map(smiles_map)
    
    missing_count = df['Real_SMILES'].isna().sum()
    if missing_count > 0:
        logging.warning(f"Dropping {missing_count} records without SMILES.")
        df = df.dropna(subset=['Real_SMILES']).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)
    
    print("\n" + "="*60)
    print("✅ DATASET HYDRATION COMPLETE")
    print("="*60)
    print(f"  • Total Biological Records : {len(df)}")
    print(f"  • Unique ChEMBL Molecule IDs: {df['Molecule_ChEMBL_ID'].nunique()}")
    print(f"  • Unique Target RNA Classes : {df['Target_ChEMBL_ID'].nunique()}")
    print(f"  • Unique Chemical Structures: {df['Real_SMILES'].nunique()}")
    print(f"  • Output Dataset Saved To   : {output_csv}")
    print("="*60 + "\n")

if __name__ == "__main__":
    input_file = "data/curated_chembl_rna_dataset.csv"
    output_file = "data/curated_chembl_rna_with_smiles.csv"
    hydrate_chembl_dataset(input_file, output_file)