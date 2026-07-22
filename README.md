# Benchmarking Machine Learning Models for RNA-Ligand Binding Prediction

A transparent, leakage-aware computational benchmark for small-molecule RNA drug discovery using curated ChEMBL bioactivity data.

---

##  Project Structure

```text
rna-ligand-binding-ml/
├── data/               # Curated ChEMBL bioactivity & benchmark CSVs (pre-included)
├── figures/            # Generated performance plots and feature importance figures
├── manuscript/         # Full manuscript draft and Markdown report
├── notebooks/          # Step-by-step analysis notebooks
│   ├── 01_data_preprocessing.ipynb
│   └── 02_ml_benchmark_and_xai.ipynb
├── .gitattributes      # GitHub language configuration
├── .gitignore          # File exclusions
├── CITATION.cff        # Citation metadata
├── LICENSE             # Open-source MIT License
├── README.md           # Documentation and reproduction guide
└── requirements.txt    # Frozen Python dependency environment
