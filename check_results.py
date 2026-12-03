"""
Compare your outputs with the published results in expected_results/.

    python check_results.py

Every number must agree within TOL. Prints PASS or FAIL for each table.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from paths import OUT_DIR  # noqa: E402

EXP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected_results")
TOL = 0.001

# (expected file, your output file, columns that identify a row)
TABLES = [
    ("survival_model_cindex.csv", "survival_model_cindex.csv", ["Configuration"]),
    ("model_benchmark_results.csv", "model_benchmark_results_reproduced.csv", ["Configuration", "Classifier"]),
    ("survival_summary.csv", "survival_summary_reproduced.csv", ["Total_Patients"]),
    ("shap_importance.csv", "shap_importance_reproduced.csv", ["Feature"]),
]

all_ok = True
for exp_name, out_name, keys in TABLES:
    out_path = os.path.join(OUT_DIR, out_name)
    if not os.path.exists(out_path):
        print(f"FAIL  {out_name}: not found in {OUT_DIR} (run the steps first)")
        all_ok = False
        continue
    exp = pd.read_csv(os.path.join(EXP, exp_name)).set_index(keys).sort_index()
    got = pd.read_csv(out_path).set_index(keys).sort_index()
    problems = []
    if list(exp.index) != list(got.index):
        problems.append("different rows")
    else:
        for col in exp.columns:
            if col not in got.columns:
                problems.append(f"missing column {col}")
            elif pd.api.types.is_numeric_dtype(exp[col]):
                diff = (exp[col] - got[col]).abs().max()
                if diff > TOL:
                    problems.append(f"{col} differs by up to {diff:.4f}")
            elif not exp[col].astype(str).equals(got[col].astype(str)):
                problems.append(f"{col} text differs")
    print(("PASS  " if not problems else "FAIL  ") + exp_name + ("" if not problems else ": " + "; ".join(problems)))
    all_ok &= not problems

print("\nAll results match the published values." if all_ok else "\nSome results do not match - see above.")
sys.exit(0 if all_ok else 1)
