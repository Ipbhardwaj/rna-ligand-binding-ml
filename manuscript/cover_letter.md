Ishaan Bhardwaj

ishaanbhardwaj007@gmail.com

22/07/2026



Editor-in-Chief

Journal of Cheminformatics



SUBJECT: Submission of original research manuscript "Machine Learning Benchmarking for Small-Molecule RNA Ligand Binding: Leakage-Aware Evaluation, Target Generalization, and Physicochemical Interpretability"



Dear Editor,



We are pleased to submit our manuscript entitled "Machine Learning Benchmarking for Small-Molecule RNA Ligand Binding: Leakage-Aware Evaluation, Target Generalization, and Physicochemical Interpretability" for consideration as a Research Article in the Journal of Cheminformatics.



Small-molecule targeting of RNA represents an important frontier in chemical biology, yet computational models frequently report inflated metrics due to data leakage or target-assay redundancy. In this study, we present an open, leakage-aware benchmarking framework evaluating 217 unique ChEMBL-derived small molecules across six distinct RNA target families using RDKit 2D physical descriptors and 1,024-bit Morgan fingerprints (ECFP4).



Key contributions of this work include:

1\. Leakage-Aware Validation Architecture: We implement strict in-fold preprocessing pipelines paired with 5-fold compound-grouped cross-validation (GroupKFold by canonical SMILES) to ensure complete chemical separation between training and evaluation folds.

2\. True Unseen Target Generalization (LOTO): We evaluate model transferability across novel biological target families using Leave-One-Target-Out cross-validation benchmarked against an empirical uniform chance baseline (0.5000 ROC-AUC). Regularized Logistic Regression achieved strong global transferability (LOTO ROC-AUC = 0.8292, MCC = 0.5786), outperforming non-linear tree ensembles.

3\. Exposing Target-Level Heterogeneity: Rather than reporting pooled global averages alone, we expose significant performance variation across held-out target classes (ranging from 0.9402 to 0.5000 LOTO ROC-AUC), providing a realistic diagnostic baseline for QSAR transferability on RNA targets.

4\. Physicochemical Attribution: TreeSHAP analysis identifies continuous 2D descriptors governing electrotopological state, partial charge surface area, and primary amine counts as primary contributors to model predictions within this dataset.



We believe this manuscript aligns closely with the scope of the Journal of Cheminformatics, offering a reproducible, open-source QSAR benchmark and critical validation insights for the computational chemistry community.



This manuscript is original, has not been published previously, and is not currently under consideration by any other journal. All authors have read and approved the final submission. All code, datasets, feature manifests, and evidence logs are publicly available in our repository: https://github.com/Ipbhardwaj/rna-ligand-binding-ml (Tag: v2.3-evidence-backed).



Thank you for your time and consideration.



Sincerely,



Ishaan Bhardwaj

Corresponding Author

