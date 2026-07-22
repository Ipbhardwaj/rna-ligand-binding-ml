# Benchmarking Machine Learning Models for RNA-Ligand Binding Prediction 
 
A transparent, leakage-aware computational benchmark for small-molecule RNA drug discovery using curated ChEMBL bioactivity data. 
 
## ?? Project Structure 
```text 
rna-ligand-binding-ml/ 
ÃÄÄ data/               # Curated ChEMBL bioactivity and benchmark CSVs 
ÃÄÄ figures/            # Performance plots and feature importance figures 
ÃÄÄ manuscript/         # Full scientific report documentation 
ÃÄÄ notebooks/          # Step-by-step pipeline execution notebooks 
³   ÃÄÄ 01_data_preprocessing.ipynb 
³   ÀÄÄ 02_ml_benchmark_and_xai.ipynb 
ÃÄÄ .gitattributes      # Override language stats to Python 
ÃÄÄ .gitignore          # File exclusions 
ÃÄÄ CITATION.cff        # Citation metadata 
ÃÄÄ LICENSE             # Open-source MIT License 
ÃÄÄ README.md           # Quickstart and reproduction guide 
ÀÄÄ requirements.txt    # Frozen Python dependency environment 
``` 
 
## ?? Quickstart & Reproducibility 
 
### 1. Environment Setup 
```bash 
git clone [https://github.com/Ipbhardwaj/rna-ligand-binding-ml.git](https://github.com/Ipbhardwaj/rna-ligand-binding-ml.git) 
cd rna-ligand-binding-ml 
conda create -n rna_ml python=3.10 -y 
conda activate rna_ml 
pip install -r requirements.txt 
``` 
 
### 2. Pipeline Execution Order 
1. **Data Curation & Preprocessing:** Run `notebooks/01_data_preprocessing.ipynb` to fetch bioactivity records from ChEMBL, filter RNA targets, clean SMILES, and calculate molecular descriptors stored in `data/`. 
2. **Benchmark & Interpretation:** Run `notebooks/02_ml_benchmark_and_xai.ipynb` to execute leakage-free `GroupKFold` cross-validation across target families, evaluate baseline models (Random Forest, Logistic Regression, XGBoost), and output feature importance plots to `figures/`. 
 
## ?? Benchmark Validation Metrics 
Running `02_ml_benchmark_and_xai.ipynb` outputs out-of-fold validation metrics matching the reported baseline performance: 
 
| Model | Validation ROC-AUC | F1-Score | 
| :--- | :---: | :---: | 
| **Random Forest** | ~0.93 | ~0.88 | 
| **Logistic Regression** | ~0.88 | ~0.82 | 
| **XGBoost** | ~0.85 | ~0.80 | 
