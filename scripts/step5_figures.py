"""
STEP 5: figures for the results chapter (ROC curves, AUC bar chart, SHAP,
Kaplan-Meier, C-index). Reads the outputs of steps 1-4.
Outputs -> outputs/figures/
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb
import shap

RS = 42
from paths import OUT_DIR, FIG_DIR
DATA = OUT_DIR
OUT = FIG_DIR
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

# ---- load ----
cohort = pd.read_csv(os.path.join(DATA, "task2_cohort.csv"))
pet = pd.read_csv(os.path.join(DATA, "features_pet.csv"))
ct = pd.read_csv(os.path.join(DATA, "features_ct.csv"))
ct2 = ct.rename(columns={c: "ctshape_" + c for c in ct.columns if c.startswith("shape_")})
data = cohort.merge(pet, on="PatientID").merge(ct2, on="PatientID")
y = data["Relapse"].astype(int).values
pet_feat = [c for c in pet.columns if c != "PatientID"]
ct_feat = [c for c in ct2.columns if c != "PatientID"]
clin = ["Age"]; data["Age"] = pd.to_numeric(data["Age"], errors="coerce").fillna(data["Age"].median())
data["Gender_num"] = data["Gender"].map({'M':1,'F':0,'1':1,'0':0,1:1,0:0}).fillna(1); clin.append("Gender_num")
for col,num in [("T-stage","T_num"),("N-stage","N_num")]:
    data[num]=data[col].astype(str).str.extract(r"(\d+)")[0].astype(float).fillna(1); clin.append(num)
clinico = clin + pet_feat + [c for c in ct_feat if c not in pet_feat]

def lasso_pipe(est):
    return Pipeline([("impute",SimpleImputer(strategy="median")),
                     ("scale",StandardScaler()),
                     ("select",SelectFromModel(Lasso(alpha=0.01,random_state=RS,max_iter=5000),threshold="mean")),
                     ("clf",est)])

outer = StratifiedKFold(5, shuffle=True, random_state=RS)

# =====================================================================
# FIG A: ROC curves for the 4 classifiers on the best config (PET)
# =====================================================================
Xp = data[pet_feat].apply(pd.to_numeric, errors="coerce").values
clfs = {"Logistic Regression": LogisticRegression(max_iter=2000,class_weight="balanced",random_state=RS),
        "SVM": SVC(probability=True,class_weight="balanced",random_state=RS),
        "Random Forest": RandomForestClassifier(random_state=RS,class_weight="balanced"),
        "XGBoost": xgb.XGBClassifier(random_state=RS,eval_metric="logloss",n_jobs=1)}
plt.figure(figsize=(7,6))
for name,est in clfs.items():
    oof=np.zeros(len(y))
    for tr,te in outer.split(Xp,y):
        p=lasso_pipe(est); p.fit(Xp[tr],y[tr]); oof[te]=p.predict_proba(Xp[te])[:,1]
    fpr,tpr,_=roc_curve(y,oof); auc=roc_auc_score(y,oof)
    plt.plot(fpr,tpr,lw=2,label=f"{name} (AUC = {auc:.3f})")
plt.plot([0,1],[0,1],"k--",lw=1,alpha=0.6,label="Chance (AUC = 0.500)")
plt.xlabel("False Positive Rate (1 - Specificity)"); plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curves - PET Radiomics Configuration (Out-of-Fold)")
plt.legend(loc="lower right"); plt.savefig(os.path.join(OUT,"fig_4_1_roc_curves.png")); plt.close()
print("ROC curves done")

# =====================================================================
# FIG B: AUC bar chart across all 5 configs x 4 classifiers
# =====================================================================
bench = pd.read_csv(os.path.join(DATA,"model_benchmark_results_reproduced.csv"))
cfg_order=["1_Clinical_Only","2_CT_Radiomics","3_PET_Radiomics","4_Combined_PET_CT","5_Clinico_Radiomic"]
cfg_lbl=["Clinical","CT","PET","PET+CT","Clinico-Rad"]
clf_order=["Logistic Regression","Support Vector Machine","Random Forest","XGBoost"]
piv=bench.pivot(index="Configuration",columns="Classifier",values="ROC_AUC_Mean").reindex(cfg_order)[clf_order]
err=bench.pivot(index="Configuration",columns="Classifier",values="ROC_AUC_Std").reindex(cfg_order)[clf_order]
x=np.arange(len(cfg_order)); w=0.2
plt.figure(figsize=(10,6))
for i,clf in enumerate(clf_order):
    plt.bar(x+(i-1.5)*w, piv[clf], w, yerr=err[clf], capsize=3, label=clf)
plt.axhline(0.5,color="grey",ls="--",lw=1,alpha=0.7)
plt.xticks(x,cfg_lbl); plt.ylim(0.45,0.75); plt.ylabel("Mean ROC-AUC (nested 5-fold CV)")
plt.title("Benchmark ROC-AUC by Configuration and Classifier")
plt.legend(ncol=2,fontsize=9); plt.savefig(os.path.join(OUT,"fig_4_2_auc_barchart.png")); plt.close()
print("AUC barchart done")

# =====================================================================
# FIG C+D: SHAP beeswarm + importance bar (RF on clinico-radiomic)
# =====================================================================
Xc=data[clinico].apply(pd.to_numeric,errors="coerce")
Xc=pd.DataFrame(SimpleImputer(strategy="median").fit_transform(Xc),columns=clinico)
rf=RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_split=5,random_state=RS,class_weight="balanced").fit(Xc,y)
sv=shap.TreeExplainer(rf).shap_values(Xc.values)
sv1 = sv[1] if isinstance(sv,list) else (sv[:,:,1] if getattr(sv,"ndim",2)==3 else sv)
sv1=np.asarray(sv1)
plt.figure(figsize=(9,7))
shap.summary_plot(sv1,Xc.values,feature_names=clinico,max_display=15,show=False)
plt.title("SHAP Summary (Beeswarm) - Clinico-Radiomic Random Forest",fontweight="bold")
plt.savefig(os.path.join(OUT,"fig_4_3_shap_beeswarm.png")); plt.close()
imp=pd.DataFrame({"f":clinico,"v":np.abs(sv1).mean(0)}).sort_values("v",ascending=False).head(15)
plt.figure(figsize=(9,7))
plt.barh(imp["f"][::-1],imp["v"][::-1],color="#2c7fb8")
plt.xlabel("Mean |SHAP value|"); plt.title("Top 15 Features by Mean Absolute SHAP",fontweight="bold")
plt.savefig(os.path.join(OUT,"fig_4_4_shap_importance_bar.png")); plt.close()
print("SHAP figures done")

# =====================================================================
# FIG E: Kaplan-Meier curves (out-of-fold RF risk, median split), 60-mo
# =====================================================================
# Same risk groups and statistics as step 4 (read from its outputs, not recomputed)
risk=pd.read_csv(os.path.join(DATA,"patient_risk_scores_and_folds.csv"))
summ=pd.read_csv(os.path.join(DATA,"survival_summary_reproduced.csv")).iloc[0]
t=risk["RFS_Days"].values/30.4375
y=risk["True_Relapse"].values.astype(int)
grp=(risk["Risk_Group"]=="High Risk").astype(int).values
def km(time,event,horizon=60):
    event=np.where(time>horizon,0,event)   # events after the horizon count as censored at the horizon
    time=np.minimum(time,horizon); order=np.argsort(time); time=time[order]; event=event[order]
    uniq=np.unique(time); surv=1.0; xs=[0.0]; ys=[1.0]
    n=len(time)
    for ut in uniq:
        at_risk=np.sum(time>=ut); d=np.sum((time==ut)&(event==1))
        if at_risk>0: surv*= (1-d/at_risk)
        xs.append(ut); ys.append(surv)
    return np.array(xs),np.array(ys)
plt.figure(figsize=(8,6))
for g,lab,col in [(0,"Low Risk","#2166ac"),(1,"High Risk","#b2182b")]:
    xs,ys=km(t[grp==g],y[grp==g])
    plt.step(xs,ys,where="post",lw=2.2,color=col,label=f"{lab} (N={np.sum(grp==g)})")
plt.ylim(0,1.02); plt.xlim(0,60)
plt.xlabel("Time since treatment (months)"); plt.ylabel("Recurrence-Free Survival probability")
p=summ["Log_Rank_p_value"]
plt.title("Kaplan-Meier RFS by Model Risk Group\n"
          f"HR = {summ['Hazard_Ratio']:.2f} (95% CI {summ['HR_95CI_Lower']:.2f}-{summ['HR_95CI_Upper']:.2f}), "
          + ("log-rank p < 0.0001" if p < 1e-4 else f"log-rank p = {p:.4f}"))
plt.legend(loc="lower left"); plt.savefig(os.path.join(OUT,"fig_4_5_kaplan_meier.png")); plt.close()
print("Kaplan-Meier done")

print("\nAll figures written to:", OUT)
for f in sorted(os.listdir(OUT)): print("  -", f)
