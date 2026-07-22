Ishaan Bhardwaj

ishaanbhardwaj007@gmail.com

22/07/2026



Editor-in-Chief

Journal of Cheminformatics



SUBJECT: Submission of original research manuscript "Machine Learning Benchmarking for Small-Molecule RNA Ligand Binding: Leakage-Aware Evaluation, Target Generalization, and Physicochemical Interpretability"



Dear Editor,



We are pleased to submit our manuscript entitled "Machine Learning Benchmarking for Small-Molecule RNA Ligand Binding: Leakage-Aware Evaluation, Target Generalization, and Physicochemical Interpretability" for consideration as a Research Article in the Journal of Cheminformatics.



Small-molecule targeting of RNA represents an important frontier in chemical biology, yet computational models frequently report inflated metrics due to data leakage or target-assay redundancy. Rather than proposing a new machine learning algorithm, this manuscript provides a diagnostic audit of evaluation practices in small-molecule RNA QSAR, evaluating 217 unique ChEMBL-derived small molecules across six RNA target classes using RDKit 2D physical descriptors and 1,024-bit Morgan fingerprints (ECFP4).



Key contributions of this work include:

1\. Leakage-Aware Validation Architecture: We implement strict in-fold preprocessing pipelines paired with 5-fold compound-grouped cross-validation (GroupKFold by canonical SMILES) to ensure complete chemical separation between training and evaluation folds.

2\. True Unseen Target Generalization (LOTO): We evaluate model transferability across novel biological target families using Leave-One-Target-Out cross-validation benchmarked against an empirical uniform chance baseline (0.5000 ROC-AUC). Regularized Logistic Regression achieved strong global transferability (LOTO ROC-AUC = 0.8292, MCC = 0.5786), outperforming non-linear tree ensembles.

3\. Exposing Target-Level Heterogeneity: Rather than reporting pooled global averages alone, we expose performance variation across held-out target classes (ranging from 0.9402 to 0.5000 LOTO ROC-AUC), providing a realistic diagnostic baseline for QSAR transferability on RNA targets. We explicitly note that our per-target analysis is necessarily constrained by available public bioactivity data to four dual-class evaluation targets (with two single-class reference targets), as discussed in Section 4.

4\. Physicochemical Attribution: TreeSHAP analysis identifies continuous 2D descriptors governing electrotopological state, partial charge surface area, and primary amine counts as primary contributors to model predictions within this dataset.



We would like to note for the editorial team that while several recent deep learning frameworks (e.g., RNAmigos, SMARTBind) evaluate RNA-ligand binding, our benchmark intentionally focuses on a diagnostic evaluation of baseline 2D QSAR representations, leakage control, and target-level transferability under Leave-One-Target-Out (LOTO) validation. Because 3D graph neural network and transformer architectures require structural PDB coordinates or specialized sequence representations not uniform across public ChEMBL bioactivity records, direct head-to-head re-evaluation of these models on identical held-out splits was beyond the scope of this study. Instead, our manuscript establishes a controlled, leak-free classical baseline against which future deep learning representations can be rigorously evaluated under target-held-out conditions.



We believe this manuscript aligns closely with the scope of the Journal of Cheminformatics, offering a reproducible, open-source QSAR benchmark and critical validation insights for the computational chemistry community.



This manuscript is original, has not been published previously, and is not currently under consideration by any other journal. All authors have read and approved the final submission. All code, datasets, feature manifests, and evidence logs are publicly available in our repository: https://github.com/Ipbhardwaj/rna-ligand-binding-ml (Tag: v2.4-peer-review-ready).



Thank you for your time and consideration.



Sincerely,



Ishaan Bhardwaj

Corresponding Author

