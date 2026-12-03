"""
=============================================================================
STEP 3: RECURRENCE-FREE SURVIVAL (RFS) MODELLING  --  primary analysis
Author : Ogundero Azeez Abiodun (MSc Medical Physics, CMUL)

Predicts time to recurrence with censoring (survival analysis), not a
yes/no classifier.

METHOD
------
  * Endpoint     : Recurrence-Free Survival (time = RFS days, event = Relapse)
  * Models       : Cox Proportional-Hazards (lifelines, penalizer 0.1); Random
                   Survival Forest only if scikit-survival is installed (it was
                   not installed for the reported results).
  * Feature sel. : univariate Cox screen keeping the 10 strongest features,
                   with imputation and scaling, all fitted inside each training
                   fold only (no leakage).
  * Evaluation   : Harrell's concordance index (C-index), mean +/- SD over a
                   5-fold cross-validation (random seed 42).
  * Configs      : Clinical, CT, PET, PET+CT, Clinico-radiomic.
  * Output       : survival_model_cindex.csv
=============================================================================
"""
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

RS = 42
from paths import OUT_DIR
DATA = OUT_DIR   # cohort and feature tables written by steps 1 and 2
OUT = OUT_DIR

# optional Random Survival Forest
try:
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    HAVE_RSF = True
except Exception:
    HAVE_RSF = False

print("=" * 70)
print("RECURRENCE-FREE SURVIVAL (RFS) MODELLING  --  time-to-event analysis")
print("Random Survival Forest available:", HAVE_RSF)
print("=" * 70)

# ---- load + build features (same construction as the classification script) ----
cohort = pd.read_csv(os.path.join(DATA, "task2_cohort.csv"))
pet = pd.read_csv(os.path.join(DATA, "features_pet.csv"))
ct = pd.read_csv(os.path.join(DATA, "features_ct.csv"))
ct2 = ct.rename(columns={c: "ctshape_" + c for c in ct.columns if c.startswith("shape_")})
data = cohort.merge(pet, on="PatientID").merge(ct2, on="PatientID")

T = pd.to_numeric(data["RFS"], errors="coerce").values.astype(float)       # time (days)
E = pd.to_numeric(data["Relapse"], errors="coerce").values.astype(int)     # event 1/0
print(f"\nN = {len(data)} | events = {int(E.sum())} | censored = {int((E==0).sum())} "
      f"({E.mean()*100:.1f}% event rate)")

clin = ["Age"]; data["Age"] = pd.to_numeric(data["Age"], errors="coerce").fillna(data["Age"].median())
data["Gender_num"] = data["Gender"].map({'M':1,'F':0,'1':1,'0':0,1:1,0:0}).fillna(1); clin.append("Gender_num")
for col, num in [("T-stage","T_num"), ("N-stage","N_num")]:
    data[num] = data[col].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(1); clin.append(num)
pet_feat = [c for c in pet.columns if c != "PatientID"]
ct_feat = [c for c in ct2.columns if c != "PatientID"]
CONFIGS = {
    "1_Clinical_Only":    clin,
    "2_CT_Radiomics":     ct_feat,
    "3_PET_Radiomics":    pet_feat,
    "4_Combined_PET_CT":  pet_feat + [c for c in ct_feat if c not in pet_feat],
    "5_Clinico_Radiomic": clin + pet_feat + [c for c in ct_feat if c not in pet_feat],
}

cv = KFold(n_splits=5, shuffle=True, random_state=RS)


def cox_cindex(X, cols, n_keep=10):
    """5-fold CV C-index for a Cox model with simple univariate pre-selection,
    all fitted inside the training fold (no leakage)."""
    scores = []
    for tr, te in cv.split(X):
        imp = SimpleImputer(strategy="median").fit(X[tr])
        Xtr, Xte = imp.transform(X[tr]), imp.transform(X[te])
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        # univariate Cox screen on TRAIN only -> keep strongest n_keep features
        keep = pick_features(Xtr, T[tr], E[tr], cols, n_keep)
        dtr = pd.DataFrame(Xtr[:, keep], columns=[cols[i] for i in keep])
        dtr["T"] = T[tr]; dtr["E"] = E[tr]
        try:
            cph = CoxPHFitter(penalizer=0.1).fit(dtr, "T", "E")
            risk = cph.predict_partial_hazard(
                pd.DataFrame(Xte[:, keep], columns=[cols[i] for i in keep])).values.ravel()
            c = concordance_index(T[te], -risk, E[te])
        except Exception:
            c = 0.5
        scores.append(c)
    return np.mean(scores), np.std(scores)


def pick_features(Xtr, t, e, cols, n_keep):
    """Rank features by univariate Cox |coef| on training fold; return indices."""
    scoresp = []
    for j in range(Xtr.shape[1]):
        d = pd.DataFrame({"x": Xtr[:, j], "T": t, "E": e})
        try:
            cph = CoxPHFitter(penalizer=0.5).fit(d, "T", "E")
            scoresp.append(abs(cph.params_["x"]))
        except Exception:
            scoresp.append(0.0)
    order = np.argsort(scoresp)[::-1]
    return list(order[:min(n_keep, Xtr.shape[1])])


def rsf_cindex(X, n_keep=20):
    from sksurv.metrics import concordance_index_censored
    scores = []
    for tr, te in cv.split(X):
        imp = SimpleImputer(strategy="median").fit(X[tr])
        Xtr, Xte = imp.transform(X[tr]), imp.transform(X[te])
        ytr = Surv.from_arrays(E[tr].astype(bool), T[tr])
        rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=15,
                                   max_features="sqrt", random_state=RS, n_jobs=-1)
        rsf.fit(Xtr, ytr)
        risk = rsf.predict(Xte)
        c = concordance_index_censored(E[te].astype(bool), T[te], risk)[0]
        scores.append(c)
    return np.mean(scores), np.std(scores)


# ---- run across configs ----
rows = []
for name, cols in CONFIGS.items():
    cols = [c for c in cols if c in data.columns]
    X = data[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    cm, cs = cox_cindex(X, cols)
    row = {"Configuration": name, "Cox_Cindex_Mean": cm, "Cox_Cindex_Std": cs}
    print(f"  {name:20s} | Cox  C-index = {cm:.3f} +/- {cs:.3f}", end="")
    if HAVE_RSF:
        rm, rs_ = rsf_cindex(X)
        row["RSF_Cindex_Mean"] = rm; row["RSF_Cindex_Std"] = rs_
        print(f"   | RSF C-index = {rm:.3f} +/- {rs_:.3f}")
    else:
        print()
    rows.append(row)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "survival_model_cindex.csv"), index=False)

col = "RSF_Cindex_Mean" if (HAVE_RSF and "RSF_Cindex_Mean" in res) else "Cox_Cindex_Mean"
best = res.loc[res[col].idxmax()]
print(f"\nBEST survival model: {best.Configuration} ({col.split('_')[0]} C-index = {best[col]:.3f})")
print("\nNOTE: C-index 0.5 = random, 1.0 = perfect ordering of survival times.")
print("Outputs ->", os.path.join(OUT, "survival_model_cindex.csv"))
