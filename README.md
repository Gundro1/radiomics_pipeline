# Radiomics pipeline: predicting recurrence-free survival in head and neck cancer from FDG-PET/CT

A reproducible Python pipeline that turns pre-treatment FDG-PET/CT scans into radiomic features with **PyRadiomics** and tests whether they predict **recurrence-free survival (RFS)** in head and neck cancer better than clinical data alone. It was developed on the public **HECKTOR 2025** dataset (651 patients, 7 centres).

**Research:** M.Sc. Medical Physics thesis, *Radiomic Feature Extraction and Machine Learning-Based Prediction of Recurrence-Free Survival in Head and Neck Cancer Using FDG-PET/CT Imaging*, College of Medicine, University of Lagos (2026). Supervisors: Dr. Bidemi I. Akinlade and Prof. N.K. Iruhe. The full thesis is available on request.

**Author:** Ogundero Azeez Abiodun

---

## Main findings

| Input set | Cox C-index (mean ± SD, 5-fold CV) | Best classifier AUC (nested CV) |
|---|---|---|
| Clinical only (age, sex, T-stage, N-stage) | 0.604 ± 0.045 | 0.611 (logistic regression) |
| CT radiomics | 0.621 ± 0.061 | 0.620 (logistic regression) |
| **PET radiomics** | **0.624 ± 0.059** | **0.668 (SVM)** |
| PET + CT | 0.617 ± 0.062 | 0.665 (SVM) |
| All combined | 0.618 ± 0.063 | 0.653 (SVM) |

- **Imaging adds a modest signal.** PET and CT features ranked patients slightly better than clinical data alone (C-index 0.624 and 0.621 vs 0.604). Combining sources did not help.
- **A high AUC can mislead.** The highest AUC (0.668, SVM on PET) came from a model that detected **none** of the recurrences at the usual 0.5 threshold. Logistic regression on PET had a similar AUC (0.656) and detected 56%. For time-to-event data, a survival model and the C-index are the better main measure.
- **The risk score separates patients.** Patients split at the median of an out-of-fold risk score had about **2.3 times the rate of recurrence** in the high-risk group: hazard ratio 2.31 (95% CI 1.61–3.33), log-rank χ² = 21.54, p = 3 × 10⁻⁶.
- **What the model relied on:** PET texture (GLCM maximum probability, GLRLM low grey-level run emphasis) and tumour size and shape. T-stage ranked 116th of 148 inputs.

All results come from internal cross-validation on one dataset, so they need external testing before any clinical use.

<p align="center">
  <img src="docs/figures/kaplan_meier.png" width="48%" alt="Kaplan-Meier curves for high- and low-risk groups">
  <img src="docs/figures/auc_by_input_set.png" width="48%" alt="Classifier AUC by input set">
</p>
<p align="center">
  <img src="docs/figures/shap_top15.png" width="60%" alt="Top 15 features by mean absolute SHAP value">
</p>

---

## Pipeline

```mermaid
flowchart LR
    A["HECKTOR 2025 data<br/>PET, CT, tumour masks,<br/>clinical table"] --> B["Step 1<br/>Cohort and checks<br/>678 → 651 patients"]
    B --> C["Step 2<br/>PyRadiomics features<br/>130 per patient"]
    C --> D["Step 3<br/>Cox survival model<br/>C-index (primary)"]
    C --> E["Step 4<br/>4 classifiers (AUC)<br/>SHAP, risk groups"]
    D --> F["Step 5<br/>Figures"]
    E --> F
    F --> G["check_results.py<br/>compare with<br/>expected_results/"]
```

| Step | Script | What it does | Main output (in `outputs/`) |
|---|---|---|---|
| 1 | `scripts/step1_build_cohort.py` | Reads the clinical table, keeps Task 2 patients, checks each has CT, PET and a tumour mask (27 without a mask removed) | `task2_cohort.csv`, `image_metadata.csv` |
| 2 | `scripts/step2_extract_features.py` | Puts CT, PET and mask on one 1 mm grid and extracts 130 PyRadiomics features | `radiomic_features_all.csv`, `features_ct.csv`, `features_pet.csv` |
| 3 | `scripts/step3_survival_cindex.py` | Cox survival model for each input set, 5-fold cross-validation, C-index | `survival_model_cindex.csv` |
| 4 | `scripts/step4_classifiers_shap_risk_groups.py` | Logistic regression, SVM, random forest and XGBoost (nested CV, AUC); SHAP; risk groups with Kaplan-Meier, log-rank and hazard ratio | `model_benchmark_results_reproduced.csv`, `shap_importance_reproduced.csv`, `survival_summary_reproduced.csv` |
| 5 | `scripts/step5_figures.py` | Figures | `outputs/figures/` |

## How to reproduce

**1. Get the data.** The data are not included here, because the HECKTOR terms do not allow them to be shared again. Register at <https://hecktor25.grand-challenge.org/>, accept the data terms and download the training data. You need this layout:

```
data/
├── HECKTOR_2025_Training_EHR_with_Data_Dictionary.xlsx
├── CHUM-001/
│   ├── CHUM-001__CT.nii.gz
│   ├── CHUM-001__PT.nii.gz
│   └── CHUM-001.nii.gz        (tumour mask)
└── ...
```

Put it at `./data`, or set `HECKTOR_DATA` to its location. Results go to `./outputs` (set `HECKTOR_OUT` to change this). Both folders are ignored by Git.

**2. Install** (Python 3.9; PyRadiomics 3.1.0 has pre-built Windows files only up to Python 3.9):

```
conda env create -f environment.yml
conda activate hecktor-radiomics
```

Without conda: create a Python 3.9 environment and run `pip install --only-binary pyradiomics -r requirements.txt`.

**3. Run:**

```
python run_all.py
```

This runs steps 1–5 and then `check_results.py`, which prints **PASS** for each results table that matches `expected_results/`. To start at a later step, use `python run_all.py --from 3`. Step 2 is the slow one (several hours on a laptop). `HECKTOR_WORKERS` sets how many patients run in parallel.

## Method settings

**Images (step 2).**
- Region: every mask voxel (`mask > 0`). HECKTOR masks label the primary tumour and the involved lymph nodes separately; both are included.
- Grid: one 1 × 1 × 1 mm grid around the region plus 10 mm. CT and PET use B-spline resampling and the mask uses nearest neighbour, all matched by position in space.
- Intensities: CT clipped to −125 to +275 HU. PET kept in SUV.

**Features (step 2).** PyRadiomics 3.1.0, 3D, no extra normalisation:
- 14 shape features
- 18 first-order, 24 GLCM and 16 GLRLM features for each of CT and PET
- 130 in total
- Grey levels use a fixed bin width: 25 HU for CT, 0.25 SUV for PET.

**Input sets:**
- Clinical: age, sex, T-stage, N-stage
- CT: 14 shape + 58 CT features
- PET: 14 shape + 58 PET features
- PET + CT: 144 features
- All combined: 148 features

**Survival model (step 3).** 5-fold cross-validation, seed 42. Inside each training fold:
1. median imputation and standard scaling
2. a univariate Cox screen keeping the 10 strongest features
3. a penalised Cox model (penalty 0.1, lifelines)

The model is scored with Harrell's C-index.

**Classifiers (step 4).**
- Validation: nested stratified cross-validation, 5 outer and 4 inner folds, seed 42.
- Inside each training fold: median imputation, standard scaling, LASSO selection (alpha 0.01) and a grid search.
- Class weights are balanced, except for XGBoost.
- Score: ROC-AUC, with accuracy, F1, sensitivity and specificity.

**SHAP and risk groups (step 4).**
- SHAP: TreeSHAP on a random forest fitted to all 651 patients with the combined input set.
- Risk groups: out-of-fold random-forest probabilities on the combined set, split at the median.
- Statistics: Kaplan-Meier curves, log-rank test, and the hazard ratio from a Cox model on the group label.

**Reproducibility.**
- Every step uses fixed seeds.
- Two full runs of steps 3–5 on the same features gave identical results.
- Repeating the extraction on a test set of patients gave identical features.

## Limitations

- Internal cross-validation only; there is no external test set.
- In the PET + CT and combined input sets the 14 shape features appear twice, once from each scan's table (prefixed `ctshape_` for CT). The CT-only and PET-only sets are not affected.
- SHAP is fitted on all patients, so it describes the model, not its performance on new patients.
- HPV status is not used (recorded for 522 of 651 patients).
- The region includes lymph nodes as well as the primary tumour.

## Repository layout

```
├── run_all.py                 run steps 1-5, then check the results
├── check_results.py           compare outputs with expected_results/
├── scripts/                   the five pipeline steps + paths.py (folder settings)
├── expected_results/          published result tables (no patient-level data)
├── docs/figures/              figures shown above
├── environment.yml            conda environment (Python 3.9)
└── requirements.txt           exact package versions
```

## Citation

If you use this code, please cite it using `CITATION.cff`, together with the HECKTOR 2025 dataset paper as the data terms require (Saeed et al., 2025, arXiv:2509.00367).

## Licence

Code: MIT (see `LICENSE`). Data: HECKTOR 2025 terms of use (non-commercial research, with attribution). The data are not part of this repository.
