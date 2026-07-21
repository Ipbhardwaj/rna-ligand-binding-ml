# Interpretable Machine Learning Framework for Predicting Small-Molecule Binding to RNA Motifs

**Author:** ishaan bhardwaj  
**Repository:** https://github.com/[ipbhardwaj]/rna_ligand_ml (In Preparation)  
**Target Research Group:** Laboratory of Bioinformatics and Protein Engineering, IIMCB Warsaw  

---

## Abstract
Small-molecule targeted RNA therapeutics present a transformative frontier in drug discovery. However, predicting non-covalent ligand binding to flexible RNA motifs remains computationally challenging. In this study, we present a baseline machine learning framework designed to predict RNA-ligand binding status based on structural and physiochemical properties, integrated with Explainable AI (XAI) feature ranking to elucidate key molecular drivers.

---

## 1. Methodology
- **Dataset Construction:** Curated multi-feature interactions incorporating RNA structural metrics (GC content, sequence length) and ligand physiochemical properties (LogP, molecular weight, hydrogen bond donors/acceptors).
- **Model Architecture:** Implemented an ensemble Random Forest Classifier ($n = 100$ estimators) trained with an 80/20 train-test validation split.
- **Explainable AI (XAI):** Extracted mean decrease in impurity (Gini importance) across decision trees to interpret key structural determinants of ligand interaction.

---

## 2. Key Results
- **Predictive Performance:** The baseline model achieved **67.50% overall classification accuracy** on unseen test pairs.
- **XAI Feature Determinants:** 
  1. **LogP Hydrophobicity** identified as the primary contributor (~0.28 importance score).
  2. **Molecular Weight (Da)** served as the secondary structural constraint (~0.22 importance score).
  3. **GC Content** represented the dominant RNA-specific sequence predictor (~0.19 importance score).

---

## 3. Alignment with DeepLeaRNA Project Goals
This computational pipeline directly reflects the core objectives of the DeepLeaRNA initiative:
- Integration of ligand molecular descriptors and RNA sequence features.
- Application of interpretable machine learning (XAI) to move beyond black-box predictions.
- Scalable workflow ready for expansion to deep learning architectures (e.g., PyTorch GNNs for 3D RNA-ligand complexes).