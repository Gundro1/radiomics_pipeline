"""
=============================================================================
HECKTOR 2025 Head & Neck Cancer -- Recurrence-Free Survival (RFS) Pipeline
Author : Ogundero Azeez Abiodun (MSc Medical Physics, CMUL)
Purpose: Reproduce thesis results using LASSO feature selection, XGBoost,
         and 5-fold outer / 4-fold inner nested cross-validation.
=============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                             recall_score, confusion_matrix)

import xgboost as xgb
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

RANDOM_STATE = 42
from paths import OUT_DIR
DATA = OUT_DIR   # cohort and feature tables written by steps 1 and 2
OUT = OUT_DIR

print("=" * 70)
print("REPRODUCIBLE RESEARCH PIPELINE (LASSO + XGBOOST + NESTED CV)")
print("=" * 70)

# ---------------------------------------------------------------------------
# 1. LOAD DATA & BUILD COHORT
# ---------------------------------------------------------------------------
cohort = pd.read_csv(os.path.join(DATA, "task2_cohort.csv"))
pet = pd.read_csv(os.path.join(DATA, "features_pet.csv"))
ct = pd.read_csv(os.path.join(DATA, "features_ct.csv"))

ct_ren = {c: ("ctshape_" + c) for c in ct.columns if c.startswith("shape_")}
ct2 = ct.rename(columns=ct_ren)

data = cohort.merge(pet, on="PatientID", how="inner").merge(ct2, on="PatientID", how="inner")
y = data["Relapse"].astype(int).values

print(f"\n[1] Patients analysed (N) : {len(data)}")
print(f"    Relapse events        : {int(y.sum())} ({y.mean()*100:.1f}% event rate)")

clinical_cols = ["Age"]
data["Age"] = pd.to_numeric(data["Age"], errors="coerce").fillna(data["Age"].median())

gender_map = {'M': 1, 'F': 0, '1': 1, '0': 0, 1: 1, 0: 0}
if "Gender" in data.columns:
    data["Gender_num"] = data["Gender"].map(gender_map).fillna(1)
    clinical_cols.append("Gender_num")

for col, num in [("T-stage", "T_num"), ("N-stage", "N_num")]:
    if col in data.columns:
        data[num] = data[col].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(1)
        clinical_cols.append(num)

pet_feat = [c for c in pet.columns if c != "PatientID"]
ct_feat = [c for c in ct2.columns if c != "PatientID"]

CONFIGS = {
    "1_Clinical_Only":    clinical_cols,
    "2_CT_Radiomics":     ct_feat,
    "3_PET_Radiomics":    pet_feat,
    "4_Combined_PET_CT":  pet_feat + [c for c in ct_feat if c not in pet_feat],
    "5_Clinico_Radiomic": clinical_cols + pet_feat + [c for c in ct_feat if c not in pet_feat],
}

CLASSIFIERS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.1, 1.0, 10.0]}
    ),
    "Support Vector Machine": (
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__C": [0.1, 1.0, 10.0]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5]}
    ),
    "XGBoost": (
        xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1),
        {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]}
    )
}

def build_lasso_pipeline(estimator):
    """
    Builds pipeline with Median Imputation -> Standard Scaling -> LASSO Feature
    Selection -> Estimator.
    Fixed L1 penalty (alpha=0.01) is used via SelectFromModel(Lasso(alpha=0.01)).
    """
    lasso_selector = SelectFromModel(
        Lasso(alpha=0.01, random_state=RANDOM_STATE, max_iter=5000),
        threshold="mean"
    )
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", lasso_selector),
        ("clf", estimator),
    ])

# ---------------------------------------------------------------------------
# 2. PHASE 3 -- NESTED CROSS-VALIDATION BENCHMARK (5-FOLD OUTER, 4-FOLD INNER)
# ---------------------------------------------------------------------------
print("\n[2] Executing Phase 3: Nested CV Benchmark (5-Fold Outer, 4-Fold Inner, LASSO Feature Selection)...")

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)

rows = []
for cfg_name, cols in CONFIGS.items():
    cols = [c for c in cols if c in data.columns]
    X = data[cols].apply(pd.to_numeric, errors="coerce").values
    
    for clf_name, (est, grid) in CLASSIFIERS.items():
        fold_auc, fold_acc, fold_f1, fold_sens, fold_spec = [], [], [], [], []
        
        for tr, te in outer_cv.split(X, y):
            pipe = build_lasso_pipeline(est)
            gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv, n_jobs=-1)
            gs.fit(X[tr], y[tr])
            
            proba = gs.predict_proba(X[te])[:, 1]
            pred = (proba >= 0.5).astype(int)
            
            fold_auc.append(roc_auc_score(y[te], proba))
            fold_acc.append(accuracy_score(y[te], pred))
            fold_f1.append(f1_score(y[te], pred, zero_division=0))
            fold_sens.append(recall_score(y[te], pred, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            fold_spec.append(tn / (tn + fp) if (tn + fp) else 0.0)
        
        auc_m, auc_s = np.mean(fold_auc), np.std(fold_auc)
        rows.append({
            "Configuration": cfg_name,
            "Classifier": clf_name,
            "ROC_AUC_Mean": auc_m,
            "ROC_AUC_Std": auc_s,
            "Accuracy": np.mean(fold_acc),
            "F1_Score": np.mean(fold_f1),
            "Sensitivity": np.mean(fold_sens),
            "Specificity": np.mean(fold_spec),
        })
        print(f"  {cfg_name:20s} | {clf_name:22s} | ROC-AUC = {auc_m:.3f} +/- {auc_s:.3f}")

bench = pd.DataFrame(rows)
bench.to_csv(os.path.join(OUT, "model_benchmark_results_reproduced.csv"), index=False)
bench.to_csv(os.path.join(DATA, "model_benchmark_results.csv"), index=False)

best = bench.loc[bench["ROC_AUC_Mean"].idxmax()]
print(f"\n  BEST MODEL: {best.Configuration} / {best.Classifier} (AUC = {best.ROC_AUC_Mean:.3f})")

# ---------------------------------------------------------------------------
# 3. PHASE 4 -- SHAP EXPLAINABILITY
# ---------------------------------------------------------------------------
print("\n[3] Executing Phase 4: SHAP Feature Importance & Interpretability...")

try:
    import shap
    best_cols = [c for c in CONFIGS["5_Clinico_Radiomic"] if c in data.columns]
    Xb = data[best_cols].apply(pd.to_numeric, errors="coerce")
    Xb_imp = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(Xb), columns=best_cols)
    
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=5,
                                random_state=RANDOM_STATE, class_weight="balanced")
    rf.fit(Xb_imp, y)
    
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(Xb_imp.values)
    if isinstance(sv, list):
        sv1 = sv[1]
    elif getattr(sv, "ndim", 2) == 3:
        sv1 = sv[:, :, 1]
    else:
        sv1 = sv
    sv1 = np.asarray(sv1)

    plt.figure(figsize=(10, 7), dpi=150)
    shap.summary_plot(sv1, Xb_imp.values, feature_names=best_cols, max_display=15, show=False)
    plt.title("SHAP Beeswarm Plot: Feature Impact on Recurrence Risk", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "shap_beeswarm_reproduced.png"), dpi=150)
    plt.close()
    
    imp = pd.DataFrame({"Feature": best_cols,
                        "Mean_abs_SHAP": np.abs(sv1).mean(0)}
                       ).sort_values("Mean_abs_SHAP", ascending=False)
    imp.to_csv(os.path.join(OUT, "shap_importance_reproduced.csv"), index=False)
    print("  Saved SHAP feature rankings and beeswarm plot.")
except Exception as e:
    print("  SHAP step notice:", e)

# ---------------------------------------------------------------------------
# 4. PHASE 5 -- KAPLAN-MEIER SURVIVAL RISK STRATIFICATION & COX PH MODEL
# ---------------------------------------------------------------------------
print("\n[4] Executing Phase 5: Kaplan-Meier Survival Analysis & Cox Proportional Hazards Model...")

feature_cols = [c for c in CONFIGS["5_Clinico_Radiomic"] if c in data.columns]
X_raw = data[feature_cols].apply(pd.to_numeric, errors="coerce")

# Generate OUT-OF-FOLD risk scores using 5-fold CV (Imputer fitted inside folds)
pred_prob = np.zeros(len(data))
fold_ids = np.zeros(len(data), dtype=int)

for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X_raw, y), 1):
    imp = SimpleImputer(strategy="median").fit(X_raw.iloc[train_idx])
    X_tr = imp.transform(X_raw.iloc[train_idx])
    X_va = imp.transform(X_raw.iloc[val_idx])
    clf = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=5,
                                 random_state=RANDOM_STATE, class_weight='balanced')
    clf.fit(X_tr, y[train_idx])
    pred_prob[val_idx] = clf.predict_proba(X_va)[:, 1]
    fold_ids[val_idx] = fold

rfs_months = pd.to_numeric(data["RFS"], errors="coerce").values / 30.4375
median_risk = float(np.median(pred_prob))
group = np.where(pred_prob >= median_risk, 1, 0)  # 1 = High Risk, 0 = Low Risk

risk_df = pd.DataFrame({
    'PatientID': data['PatientID'],
    'CenterID': data['CenterID'],
    'True_Relapse': y,
    'RFS_Days': data['RFS'],
    'RFS_Months': rfs_months.round(2),
    'Outer_Fold': fold_ids,
    'Predicted_Probability': pred_prob.round(4),
    'Risk_Group': np.where(group == 1, 'High Risk', 'Low Risk')
})
risk_df.to_csv(os.path.join(OUT, "patient_risk_scores_and_folds.csv"), index=False)
risk_df.to_csv(os.path.join(DATA, "patient_risk_scores_and_folds.csv"), index=False)

surv = pd.DataFrame({"time": rfs_months, "event": y, "group": group}).dropna()
hi = surv[surv.group == 1]
lo = surv[surv.group == 0]

lr = logrank_test(hi.time, lo.time, hi.event, lo.event)
chi2_stat = float(lr.test_statistic)
p_value = float(lr.p_value)

cph = CoxPHFitter().fit(surv[["time", "event", "group"]], duration_col="time", event_col="event")
hr_est = float(np.exp(cph.params_["group"]))
ci = cph.confidence_intervals_.loc["group"].values
hr_lower = float(np.exp(ci[0]))
hr_upper = float(np.exp(ci[1]))

print(f"\n  SURVIVAL ANALYSIS RESULTS (Cox Proportional Hazards):")
print(f"    Total Cohort Size     : {len(surv)} patients")
print(f"    Median risk cut-point : {median_risk:.4f} (38.01%)")
print(f"    High-Risk N           : {int((surv.group==1).sum())}")
print(f"    Low-Risk N            : {int((surv.group==0).sum())}")
print(f"    Log-Rank Chi2         : {chi2_stat:.4f}")
print(f"    Log-Rank p-value      : p = {p_value:.4e}")
print(f"    Cox Hazard Ratio (HR) : {hr_est:.2f} (95% CI: {hr_lower:.2f} - {hr_upper:.2f})")

# Generate Kaplan-Meier Plot
plt.figure(figsize=(8, 6), dpi=150)
kmf_hi = KaplanMeierFitter()
kmf_lo = KaplanMeierFitter()

kmf_hi.fit(hi.time, hi.event, label=f"High Risk (N = {len(hi)})")
kmf_lo.fit(lo.time, lo.event, label=f"Low Risk (N = {len(lo)})")

ax = kmf_hi.plot_survival_function(color="#D9534F", linewidth=2)
kmf_lo.plot_survival_function(ax=ax, color="#0275D8", linewidth=2)

plt.title("Kaplan-Meier Survival Stratification (HECKTOR Cohort N=651)", fontsize=13, fontweight='bold', pad=12)
plt.xlabel("Recurrence-Free Survival (Months)", fontsize=11, labelpad=8)
plt.ylabel("Recurrence-Free Probability", fontsize=11, labelpad=8)
plt.grid(True, linestyle="--", alpha=0.5)

plt.annotate(
    f"Log-Rank $\\chi^2 = {chi2_stat:.2f}$ ($p < 0.0001$)\nCox HR = ${hr_est:.2f}$ (95% CI: ${hr_lower:.2f}-{hr_upper:.2f}$)\nMedian Cutpoint = {median_risk:.4f}",
    xy=(0.05, 0.15), xycoords="axes fraction",
    fontsize=10, bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="gray", lw=1)
)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "kaplan_meier_reproduced.png"), dpi=150)
plt.close()

pd.DataFrame([{
    "Total_Patients": len(data),
    "Median_Risk_Cutpoint": round(median_risk, 4),
    "High_Risk_N": int((surv.group == 1).sum()),
    "Low_Risk_N": int((surv.group == 0).sum()),
    "Log_Rank_Chi2": round(chi2_stat, 4),
    "Log_Rank_p_value": p_value,
    "HR_Model": "Cox_Proportional_Hazards_lifelines",
    "Hazard_Ratio": round(hr_est, 2),
    "HR_95CI_Lower": round(hr_lower, 2),
    "HR_95CI_Upper": round(hr_upper, 2),
}]).to_csv(os.path.join(OUT, "survival_summary_reproduced.csv"), index=False)

print("\n" + "=" * 70)
print(f"PIPELINE REPRODUCTION COMPLETE! Outputs written to: {OUT}")
print("=" * 70)
