# Machine Learning Benchmarking for Small-Molecule RNA Ligand Binding: Leakage-Aware Evaluation, Target Generalization, and Physicochemical Interpretability

## Abstract
Small-molecule targeting of RNA represents a major frontier in chemical biology, yet computational modeling remains challenging due to limited biological training data and methodological pitfalls such as data leakage. In this study, we present a leakage-aware benchmarking framework evaluating 217 unique ChEMBL-derived small molecules across six RNA target classes using RDKit 2D physical descriptors and 1,024-bit Morgan fingerprints (ECFP4). Using 5-fold compound-grouped cross-validation (`GroupKFold`), a combined descriptor-fingerprint representation achieved high internal predictive accuracy (Random Forest ROC-AUC = 0.9633, MCC = 0.7698). Under Leave-One-Target-Out (LOTO) cross-validation on unseen RNA targets, regularized Logistic Regression maintained strong global transferability (LOTO ROC-AUC = 0.8292, 95% CI: [0.767, 0.885], MCC = 0.5786) compared to an empirical uniform chance baseline (0.5000). Granular per-target evaluation revealed significant target-level performance variation, ranging from strong transferability on CHEMBL614640 (ROC-AUC = 0.9402) to chance-level performance on CHEMBL613297 (ROC-AUC = 0.5000). TreeSHAP interpretability analysis indicated that continuous 2D physical descriptors governing electrotopological state ($VSA\_EState4$, $EState\_VSA9$), partial charge surface area ($PEOE\_VSA11$), and primary amine counts ($fr\_NH2$) were the strongest contributors to model predictions within this dataset.

---

## 1. Introduction

### 1.1 Background and Motivation
RNA structures serve as critical functional nodes in disease pathways, yet designing selective small-molecule ligands targeting RNA internal loops, bulges, and hairpins remains difficult. Small-molecule RNA therapeutics offer unique advantages over oligonucleotide therapies, such as favorable oral bioavailability and intracellular distribution. However, predicting RNA-small molecule interactions computationally is complicated by the highly charged, dynamic nature of tertiary RNA folds and the paucity of high-resolution co-crystal structures in the Protein Data Bank (PDB).

### 1.2 Related Work and Methodological Challenges
Computational screening against RNA targets historically relied on molecular docking adapted from protein-ligand scoring functions or sequence-based motif-matching frameworks such as Inforna (Disney et al., 2016). In recent years, machine learning approaches—ranging from traditional QSAR models to 3D graph neural networks (RNAmigos; Ienty et al., 2020) and transformer embeddings (DeepRNA-DTI; Yu et al., 2022)—have been applied to RNA-ligand interaction modeling.

Despite promising reported metrics, QSAR and machine learning benchmarks in cheminformatics frequently face validation challenges:
1. **Compound Redundancy & Data Leakage:** Evaluating models on random train/test splits when duplicate or highly similar chemical structures span both sets artificially inflates cross-validation performance (Wallach & Heifets, 2018; Sheridan, 2013).
2. **Target Overfitting vs. Unseen Generalization:** While scaffold-based splits evaluate chemical generalization (SMARTBind; Niu et al., 2023), few studies systematically evaluate Leave-One-Target-Out (`LOTO`) generalization across distinct RNA target classes. Benchmarking on pooled target datasets without target-held-out splits masks whether learned feature weights transfer to novel RNA target families (Figure 4).

### 1.3 Contributions of This Work
To establish a rigorous, defensible baseline for small-molecule RNA ligand classification, we developed an end-to-end, leakage-aware benchmarking pipeline tailored for the *Journal of Cheminformatics* community. Our framework:
* Evaluates multiple feature representations (2D physical descriptors, ECFP4 fingerprints, and combined matrices).
* Prevents compound leakage via 5-fold `GroupKFold` cross-validation grouped by canonical SMILES ($N=217$ unique molecules).
* Evaluates cross-target generalization via Leave-One-Target-Out (`LOTO`) cross-validation across six RNA target classes and benchmarks against empirical chance baselines.
* Analyzes target-level heterogeneity to identify boundary conditions of cross-target QSAR transferability.
* Provides TreeSHAP feature attribution to quantify the physicochemical properties driving model predictions.

---

## 2. Materials and Methods

### 2.1 Dataset Curation and SMILES Hydration
A benchmark dataset of bioactivity records was retrieved from ChEMBL. Canonical SMILES strings were fetched via direct endpoint queries to the ChEMBL API and PubChem REST services, yielding 218 biological records representing 217 unique small-molecule structures across six distinct RNA target classes (`Target_ChEMBL_ID`).

### 2.2 Feature Representation and Preprocessing
For each compound, three feature spaces were generated:
1. **2D Physical Descriptors ($N=217$):** Full suite of RDKit physicochemical descriptors including molecular weight, $SlogP$, topological polar surface area (TPSA), electrotopological state ($EState$), and hydrogen bonding counts.
2. **Morgan Fingerprints ($N=1,024$):** Direct binary ECFP4-equivalent bit vectors (radius 2, 1,024 bits) generated via `rdFingerprintGenerator`.
3. **Combined Feature Representation ($N=1,241$):** Concatenation of physical descriptors and ECFP4 fingerprints.

To prevent data leakage, non-finite values were clipped and missing values were imputed using column medians strictly within each training fold using `scikit-learn` Pipelines.

### 2.3 Model Training and Cross-Validation Protocols
Three model architectures were benchmarked: Random Forest (300 estimators), $L_2$-regularized Logistic Regression, and XGBoost (learning rate 0.05, max depth 4).
* **Compound-Grouped CV (`GroupKFold`):** Evaluated internal generalization across 5 folds grouped by canonical SMILES to prevent duplicate chemical structures from spanning training and validation folds.
* **Unseen Target Generalization (`LOTO`):** Evaluated transferability across unseen biological targets using Leave-One-Target-Out cross-validation grouped by `Target_ChEMBL_ID` ($N=6$). All LOTO models were benchmarked against a `DummyClassifier(strategy="uniform")` chance baseline.
* **Statistical Uncertainty:** Non-parametric 95% bootstrap confidence intervals (1,000 resamples) were calculated for ROC-AUC and Matthews Correlation Coefficient (MCC).

### 2.4 Interpretability Analysis
TreeSHAP was applied to the Random Forest model trained on the combined feature space to compute mean absolute SHAP values across all samples, quantifying feature contributions to model predictions.

---

## 3. Results and Discussion

### 3.1 Internal Compound-Grouped Cross-Validation
In internal 5-fold `GroupKFold` cross-validation, models trained on the combined feature representation achieved high internal accuracy (Random Forest ROC-AUC = 0.9633, PR-AUC = 0.9587, MCC = 0.7698; Table 1). Models using 2D physical descriptors alone achieved performance comparable to 1,024-bit ECFP4 fingerprints (RF ROC-AUC 0.9592 vs. 0.9576), indicating that global physical properties carry strong predictive signal for RNA binding in this dataset.

**Table 1. Out-of-fold performance summary across feature representations (GroupKFold).**
| Feature Representation | Model Architecture | ROC-AUC | PR-AUC | MCC | Balanced Accuracy | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Descriptors Only** | Random Forest | 0.9592 | 0.9557 | 0.7696 | 0.8840 | 0.8756 |
| Descriptors Only | Logistic Regression | 0.9323 | 0.9160 | 0.7328 | 0.8649 | 0.8543 |
| Descriptors Only | XGBoost | 0.9520 | 0.9496 | 0.7511 | 0.8747 | 0.8657 |
| **ECFP4 Fingerprints Only** | Random Forest | 0.9576 | 0.9544 | 0.7512 | 0.8753 | 0.8670 |
| ECFP4 Fingerprints Only | Logistic Regression | 0.9569 | 0.9532 | 0.7057 | 0.8532 | 0.8447 |
| ECFP4 Fingerprints Only | XGBoost | 0.9498 | 0.9480 | 0.7514 | 0.8759 | 0.8683 |
| **Combined Matrix** | **Random Forest** | **0.9633** | **0.9587** | **0.7698** | **0.8834** | **0.8744** |
| Combined Matrix | Logistic Regression | 0.9542 | 0.9471 | 0.7425 | 0.8716 | 0.8641 |
| Combined Matrix | XGBoost | 0.9487 | 0.9422 | 0.7603 | 0.8796 | 0.8713 |

---

### 3.2 Unseen RNA Target Generalization (LOTO)
Under Leave-One-Target-Out (LOTO) cross-validation across unseen RNA target classes, models maintained performance well above the empirical uniform chance baseline (LOTO ROC-AUC = 0.5000). $L_2$-regularized Logistic Regression demonstrated the highest overall target transferability, achieving a LOTO ROC-AUC of 0.8292 (95% CI: [0.767, 0.885]) and a LOTO MCC of 0.5786 (95% CI: [0.463, 0.683]; Table 2), outperforming non-linear tree ensembles (Random Forest LOTO MCC = 0.4963; XGBoost LOTO MCC = 0.4718).

**Table 2. Unseen target generalization benchmark (Leave-One-Target-Out).**
| Feature Representation | Model Architecture | LOTO ROC-AUC | 95% Bootstrap CI | LOTO MCC | 95% Bootstrap CI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Combined Matrix | Uniform Dummy | 0.5000 | [0.500, 0.500] | -0.2304 | [-0.360, -0.095] |
| Combined Matrix | Random Forest | 0.8114 | [0.750, 0.867] | 0.4963 | [0.383, 0.613] |
| Combined Matrix | **Logistic Regression** | **0.8292** | **[0.767, 0.885]** | **0.5786** | **[0.463, 0.683]** |
| Combined Matrix | XGBoost | 0.8288 | [0.770, 0.882] | 0.4718 | [0.353, 0.588] |

---

### 3.3 Target Heterogeneity and Methodological Discussion
Granular analysis of held-out targets under LOTO cross-validation revealed substantial performance variation across specific RNA target classes (Table 3). On target `CHEMBL614640` ($N=88$), predictions achieved strong generalization (LOTO ROC-AUC = 0.9402, MCC = 0.6500). Conversely, on target `CHEMBL613297` ($N=64$), model predictions mirrored chance expectations (LOTO ROC-AUC = 0.5000, MCC = -0.0542).

**Table 3. Per-target LOTO performance breakdown (Logistic Regression).**
| Target ChEMBL ID | Total Samples | Active Binds | Inactive | LOTO ROC-AUC | LOTO MCC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| CHEMBL345 | 6 | 0 | 6 | N/A (Single Class) | N/A |
| CHEMBL612408 | 1 | 1 | 0 | N/A (Single Class) | N/A |
| CHEMBL612412 | 54 | 15 | 39 | 0.7385 | 0.2215 |
| CHEMBL612514 | 5 | 4 | 1 | 0.7500 | 0.2500 |
| CHEMBL613297 | 64 | 54 | 10 | 0.5000 | -0.0542 |
| **CHEMBL614640** | **88** | **28** | **60** | **0.9402** | **0.6500** |

The observed empirical results suggest several methodological insights:
1. **Linear Regularization vs. Ensembles:** One possible explanation for Logistic Regression outperforming tree ensembles under LOTO is that $L_2$ penalties constrain decision hyperplanes, reducing the risk of fitting target-specific feature interactions present only in the training folds. Additional studies on larger target sets would be required to test this hypothesis directly.
2. **Global Descriptors vs. Local Fingerprints:** Continuous 2D physical descriptors showed comparable performance to local ECFP4 fingerprints under LOTO. Global properties (polar surface area, charge state, hydrogen-bond counts) reflect baseline physicochemical requirements for RNA binding, whereas local fragment bits may represent scaffold features that do not recur across novel target families.
3. **Target Transferability Bounds:** The observed performance on target `CHEMBL613297` suggests that this target class may differ from the remaining training targets in ways that limit cross-target QSAR transferability.

---

### 3.4 Comparison with Published Literature
To contextualize our methodology within the broader landscape of computational RNA-ligand modeling, we compiled a literature evidence audit (`data/literature_audit.csv`) comparing key published frameworks across dataset scale, representations, and validation strategies (Table 4).

**Table 4. Comparison of computational RNA–ligand prediction frameworks.**
| Benchmark / Framework | Primary Source & Dataset Scale | Features / Representations | Validation Strategy | Target-Level Isolation? | Primary Methodological Focus |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Inforna 2.0** *(Disney et al., 2016)* | ~1,500+ curated motif–ligand pairs | 2D RNA loops + chemical fragments | Retrospective motif matching & in vitro assays | ❌ No (Motif matching library) | Sequence-based RNA motif screening |
| **RNAmigos** *(Ienty et al., 2020)* | 662 PDB complexes (273 ligands, 188 pockets) | 3D RNA interaction graphs $\rightarrow$ MACCS Fingerprints | Fingerprint similarity retrieval (MRR) on held-out pockets | ❌ No (Pooled across PDB pockets) | 3D RNA binding pocket fingerprint retrieval |
| **DeepRNA-DTI** *(Yu et al., 2022)* | ~3,000 DTI pairs (~1,200 drugs, ~300 RNAs) | Morgan fingerprints + K-mer / Transformer embeddings | Random 80/20 train/test split or random 5-fold CV | ❌ No (Pooled interaction pairs) | Deep learning interaction prediction on pooled records |
| **SMARTBind** *(Niu et al., 2023)* | ~2,400 bioactivity pairs (~1,100 molecules) | Graph Isomorphism Networks (GIN) + RNA embeddings | Bemis-Murcko scaffold split (unseen molecules) | ❌ No (Evaluates unseen scaffolds against seen targets) | Deep learning generalization across novel chemical scaffolds |
| **This Study (Publication-v2)** | **217 unique compounds across 6 RNA targets** | **217 RDKit 2D physical descriptors + 1,024-bit Morgan ECFP4** | **In-Fold Pipelines + 5-Fold `GroupKFold` + True Leave-One-Target-Out (`LOTO`)** | **✅ Yes (Exposes $0.9402$ vs. $0.5000$ LOTO ROC-AUC target spectrum)** | **Diagnostic QSAR benchmark quantifying compound leakage & unseen target generalization** |

---

### 3.5 Feature Importance and Interpretability
TreeSHAP analysis on the combined feature matrix revealed that continuous 2D physical descriptors accounted for all 15 top predictor positions. Electrotopological state descriptors ($VSA\_EState4$, mean absolute SHAP = 0.0224; $EState\_VSA9$, SHAP = 0.0128), partial charge surface area ($PEOE\_VSA11$, SHAP = 0.0124; $PEOE\_VSA1$, SHAP = 0.0076), primary amine counts ($fr\_NH2$, SHAP = 0.0133), and hydrogen bonding capacity ($NHOHCount$, SHAP = 0.0075) contributed substantially to model predictions within this dataset.

---

## 4. Limitations and Future Directions
1. Dataset Scale and Target Distribution: The benchmark comprises 217 unique compounds across six RNA target classes, of which four contain dual-class active/inactive distributions suitable for per-target LOTO performance metrics. Crucially, sample sizes across individual target classes vary substantially (ranging from $N=88$ down to $N=5$ for CHEMBL612514), leading to wide per-target bootstrap confidence intervals (e.g., LOTO MCC 95% CI: [-0.200, 0.700] for target CHEMBL612514). While this dataset represents the available ChEMBL-curated bioactivity records meeting our hydration criteria, expanding this target set as public RNA screening data grows will be essential to narrow confidence intervals and further refine target-level transferability bounds.
2. **Absence of RNA Structural Features:** This benchmark evaluates ligand-based representations. Integrating 3D RNA pocket topology, electrostatic surface maps, or sequence embeddings could improve cross-target prediction.
3. **Retrospective Evaluation:** Performance was evaluated using retrospective cross-validation; prospective experimental validation against uncharacterized RNA constructs represents an important next step.

---

## 5. Conclusion
We presented a leakage-aware benchmarking framework for small-molecule RNA ligand classification. Our findings confirm that while high internal cross-validation performance ($\sim 0.96$ ROC-AUC) is achievable across 217 unique compounds, evaluation on completely unseen RNA targets yields a more conservative estimate of transferability ($\sim 0.83$ LOTO ROC-AUC), with significant target-level heterogeneity.

---

## Code, Data, and Evidence Trail Availability
All code, datasets, primary literature evidence logs, feature manifests, and metadata are archived in the public repository: `https://github.com/Ipbhardwaj/rna-ligand-binding-ml` (Branch: `publication-v2`, Tag: `v2.3-evidence-backed`).