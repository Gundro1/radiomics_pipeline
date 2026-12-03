"""
Run the whole pipeline in order, then compare the results with expected_results/.

    python run_all.py              # steps 1-5, then the check
    python run_all.py --from 3     # start at step 3 (steps 1-2 already done)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "step1_build_cohort.py",
    "step2_extract_features.py",
    "step3_survival_cindex.py",
    "step4_classifiers_shap_risk_groups.py",
    "step5_figures.py",
]

start = 1
if "--from" in sys.argv:
    start = int(sys.argv[sys.argv.index("--from") + 1])

for n, script in enumerate(STEPS, 1):
    if n < start:
        continue
    print(f"\n######## Step {n}: {script}", flush=True)
    code = subprocess.call([sys.executable, os.path.join(HERE, "scripts", script)])
    if code != 0:
        sys.exit(f"Step {n} failed (exit code {code}). Fix the error above and re-run with --from {n}.")

sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "check_results.py")]))
