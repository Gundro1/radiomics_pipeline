"""
=============================================================================
STEP 1: DATA QUALITY CONTROL & PATIENT VERIFICATION
=============================================================================
Author  : Ogundero Azeez Abiodun (MSc Medical Physics, CMUL)
Phase   : Phase 1a - Data Exploration & Quality Assurance
Tool    : Python 3.11 + SimpleITK + pandas

PURPOSE
-------
This script inspects the raw HECKTOR 2025 dataset to:
  1. Verify that every patient has all 3 required NIfTI files (CT, PET, GTV mask).
  2. Audit voxel spacing heterogeneity across centres (CT slice thickness, PET spacing).
  3. Identify and exclude patients with missing GTV segmentation masks.
  4. Summarise the clinical EHR data (demographics, staging, relapse rates).
  5. Output a verified patient cohort list for downstream feature extraction.

INPUT
-----
  - HECKTOR 2025 Training Data folder containing patient subfolders (e.g. CHUM-001/)
    each with: PID__CT.nii.gz, PID__PT.nii.gz, PID.nii.gz (GTV mask)
  - HECKTOR_2025_Training_EHR_with_Data_Dictionary.xlsx (clinical spreadsheet)

OUTPUT
------
  - task2_cohort.csv           : Cleaned clinical cohort for Task 2 patients
  - image_metadata.csv         : Voxel spacing, dimensions, and file paths per patient
  - clinical_summary.csv       : Demographic & staging summary statistics
  - Console log of excluded patients and quality control findings
=============================================================================
"""

import os
import glob
import numpy as np
import pandas as pd

# Try to import SimpleITK for image header reading
try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    print("WARNING: SimpleITK not installed. Image header inspection will be skipped.")
    print("Install with: pip install SimpleITK")

# ── CONFIGURATION ──────────────────────────────────────────────────────────
# Folders are set in paths.py (HECKTOR_DATA / HECKTOR_OUT)
from paths import DATA_DIR as DATASET_DIR, OUT_DIR as OUTPUT_DIR
EHR_FILE    = os.path.join(DATASET_DIR, "HECKTOR_2025_Training_EHR_with_Data_Dictionary.xlsx")
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ───────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("STEP 1: DATA QUALITY CONTROL & PATIENT VERIFICATION")
print("=" * 70)

# ─── 1.1 LOAD THE CLINICAL EHR SPREADSHEET ───────────────────────────────
print("\n[1.1] Loading clinical EHR spreadsheet...")
df_clinical = pd.read_excel(EHR_FILE, sheet_name="Data")
print(f"  Total clinical records loaded: {len(df_clinical)}")
print(f"  Columns: {list(df_clinical.columns)}")

# Filter to Task 2 patients only (RFS prediction task)
if "Task 2" in df_clinical.columns:
    df_task2 = df_clinical[df_clinical["Task 2"] == 1].copy()
else:
    df_task2 = df_clinical.copy()

print(f"  Task 2 patients: {len(df_task2)}")

# ─── 1.2 SCAN THE IMAGE DIRECTORY FOR PATIENT FILES ──────────────────────
print("\n[1.2] Scanning image directory for patient NIfTI files...")

patient_dirs = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d)) and not d.startswith(".")
])

print(f"  Patient subdirectories found: {len(patient_dirs)}")

# ─── 1.3 VERIFY FILE COMPLETENESS PER PATIENT ────────────────────────────
print("\n[1.3] Verifying file completeness per patient...")

image_records = []
missing_mask_patients = []
missing_ct_patients = []
missing_pet_patients = []

for pid in patient_dirs:
    pdir = os.path.join(DATASET_DIR, pid)
    files = os.listdir(pdir)

    ct_file  = [f for f in files if f.endswith("__CT.nii.gz")]
    pet_file = [f for f in files if f.endswith("__PT.nii.gz")]
    # GTV mask is the file that does NOT have __CT or __PT suffix
    mask_file = [f for f in files if f.endswith(".nii.gz")
                 and "__CT" not in f and "__PT" not in f and "__RTDOSE" not in f]

    has_ct   = len(ct_file) > 0
    has_pet  = len(pet_file) > 0
    has_mask = len(mask_file) > 0

    record = {
        "PatientID": pid,
        "has_CT": has_ct,
        "has_PET": has_pet,
        "has_GTV_mask": has_mask,
        "CT_file": ct_file[0] if has_ct else None,
        "PET_file": pet_file[0] if has_pet else None,
        "Mask_file": mask_file[0] if has_mask else None,
    }

    # Read image headers if SimpleITK is available
    if HAS_SITK and has_ct:
        ct_img = sitk.ReadImage(os.path.join(pdir, ct_file[0]))
        record["CT_spacing"] = str(ct_img.GetSpacing())
        record["CT_size"] = str(ct_img.GetSize())

    if HAS_SITK and has_pet:
        pet_img = sitk.ReadImage(os.path.join(pdir, pet_file[0]))
        record["PET_spacing"] = str(pet_img.GetSpacing())
        record["PET_size"] = str(pet_img.GetSize())

    image_records.append(record)

    if not has_mask:
        missing_mask_patients.append(pid)
    if not has_ct:
        missing_ct_patients.append(pid)
    if not has_pet:
        missing_pet_patients.append(pid)

df_images = pd.DataFrame(image_records)

# ─── 1.4 REPORT QUALITY CONTROL FINDINGS ─────────────────────────────────
print("\n[1.4] Quality Control Summary:")
print(f"  Total patients scanned:        {len(patient_dirs)}")
print(f"  Patients with complete CT:      {df_images['has_CT'].sum()}")
print(f"  Patients with complete PET:     {df_images['has_PET'].sum()}")
print(f"  Patients with GTV mask:         {df_images['has_GTV_mask'].sum()}")
print(f"  Patients MISSING GTV mask:      {len(missing_mask_patients)}")

if missing_mask_patients:
    print(f"  Excluded patient IDs:           {missing_mask_patients[:10]}...")

# Determine the centres of excluded patients
if missing_mask_patients:
    excluded_centres = set([pid.split("-")[0] for pid in missing_mask_patients])
    print(f"  Centres with exclusions:        {excluded_centres}")

# ─── 1.5 BUILD THE VERIFIED WORKING COHORT ───────────────────────────────
print("\n[1.5] Building verified working cohort...")

valid_pids = df_images[df_images["has_GTV_mask"] == True]["PatientID"].tolist()
df_cohort = df_task2[df_task2["PatientID"].isin(valid_pids)].copy()

print(f"  Final verified cohort size: {len(df_cohort)} patients")
print(f"  (Excluded {len(df_task2) - len(df_cohort)} patients with missing GTV masks)")

# ─── 1.6 CLINICAL DEMOGRAPHICS SUMMARY ───────────────────────────────────
print("\n[1.6] Clinical Demographics Summary:")

if "Age" in df_cohort.columns:
    age = pd.to_numeric(df_cohort["Age"], errors="coerce")
    print(f"  Age: mean = {age.mean():.1f}, std = {age.std():.1f}, range = [{age.min():.0f} - {age.max():.0f}]")

if "Gender" in df_cohort.columns:
    gender_counts = df_cohort["Gender"].value_counts()
    print(f"  Gender: {dict(gender_counts)}")

if "Relapse" in df_cohort.columns:
    relapse = df_cohort["Relapse"].value_counts()
    relapse_rate = df_cohort["Relapse"].mean() * 100
    print(f"  Relapse: {dict(relapse)} ({relapse_rate:.1f}% event rate)")

if "RFS" in df_cohort.columns:
    rfs = pd.to_numeric(df_cohort["RFS"], errors="coerce")
    print(f"  RFS: median = {rfs.median():.0f} days ({rfs.median()/30.4:.1f} months)")

# ─── 1.7 SAVE OUTPUTS ────────────────────────────────────────────────────
print("\n[1.7] Saving outputs...")

df_cohort.to_csv(os.path.join(OUTPUT_DIR, "task2_cohort.csv"), index=False)
print(f"  Saved: task2_cohort.csv ({len(df_cohort)} patients)")

df_images.to_csv(os.path.join(OUTPUT_DIR, "image_metadata.csv"), index=False)
print(f"  Saved: image_metadata.csv ({len(df_images)} records)")

# Clinical summary
summary = {
    "Total_Task2_Patients": len(df_task2),
    "Excluded_Missing_Mask": len(missing_mask_patients),
    "Final_Cohort": len(df_cohort),
}
pd.DataFrame([summary]).to_csv(os.path.join(OUTPUT_DIR, "clinical_summary.csv"), index=False)
print(f"  Saved: clinical_summary.csv")

print("\n" + "=" * 70)
print("STEP 1 COMPLETE: Quality control finished.")
print(f"Working cohort: {len(df_cohort)} verified patients ready for preprocessing.")
print("=" * 70)
