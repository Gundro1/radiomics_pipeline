"""
STEP 2: RADIOMIC FEATURE EXTRACTION WITH PyRadiomics
====================================================
For each patient in the cohort from step 1:

  1. Find the tumour box (all voxels with mask > 0) in real-world millimetres and
     add a 10 mm margin.
  2. Make one 1 x 1 x 1 mm grid for that box and put CT, PET (B-spline) and the
     mask (nearest neighbour) on it. CT, PET and mask come from the scanner on
     different grids, so they are matched by position in space, not by slice number.
  3. Clip CT to -125..+275 HU. PET stays in SUV.
  4. Run PyRadiomics inside the mask: 14 shape, 18 first-order, 24 GLCM and
     16 GLRLM features. Shape is measured once; the others on CT and on PET.
     Total: 14 + 2 x 58 = 130 features.

Grey levels are grouped with a fixed bin width: 25 HU for CT and 0.25 SUV for PET.
PyRadiomics resampling is off because step 2 above already resampled the images.

Region: every voxel with mask > 0 (HECKTOR masks hold the primary tumour and the
involved lymph nodes as separate labels; both are included).

Output: radiomic_features_all.csv, features_ct.csv, features_pet.csv
"""
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor, setVerbosity

from paths import DATA_DIR, OUT_DIR

setVerbosity(logging.ERROR)

MARGIN_MM = 10.0
CT_CLIP = (-125.0, 275.0)
CT_BIN_WIDTH = 25.0      # HU
PET_BIN_WIDTH = 0.25     # SUV
CLASSES = ["shape", "firstorder", "glcm", "glrlm"]
WORKERS = int(os.environ.get("HECKTOR_WORKERS", "3"))


def make_extractor(bin_width, classes):
    ex = featureextractor.RadiomicsFeatureExtractor(
        binWidth=bin_width, resampledPixelSpacing=None, normalize=False,
        force2D=False, label=1)
    ex.disableAllFeatures()
    for c in classes:
        ex.enableFeatureClassByName(c)
    return ex


def reference_grid(mask, margin_mm=MARGIN_MM):
    """Empty 1 mm image covering the tumour plus margin, in the mask's orientation."""
    nz = np.argwhere(sitk.GetArrayViewFromImage(mask) > 0)[:, ::-1]      # (x, y, z) indices
    lo, hi = nz.min(0).astype(float) - 0.5, nz.max(0).astype(float) + 0.5
    spacing = np.array(mask.GetSpacing())
    lo -= margin_mm / spacing
    hi += margin_mm / spacing
    size = [int(np.ceil((h - l) * s)) for l, h, s in zip(lo, hi, spacing)]
    ref = sitk.Image(size, sitk.sitkFloat32)
    ref.SetSpacing((1.0, 1.0, 1.0))
    ref.SetDirection(mask.GetDirection())
    # first voxel centre sits half a millimetre inside the box
    start = mask.TransformContinuousIndexToPhysicalPoint((lo + 0.5 / spacing).tolist())
    ref.SetOrigin(start)
    return ref


def to_grid(img, ref, interp, default):
    return sitk.Resample(img, ref, sitk.Transform(), interp, default, sitk.sitkFloat32)


def extract_patient(pid):
    d = os.path.join(DATA_DIR, pid)
    ct = sitk.ReadImage(os.path.join(d, f"{pid}__CT.nii.gz"), sitk.sitkFloat32)
    pet = sitk.ReadImage(os.path.join(d, f"{pid}__PT.nii.gz"), sitk.sitkFloat32)
    mask = sitk.ReadImage(os.path.join(d, f"{pid}.nii.gz"))

    ref = reference_grid(mask)
    ct_g = sitk.Clamp(to_grid(ct, ref, sitk.sitkBSpline, -1000.0), sitk.sitkFloat32, *CT_CLIP)
    pet_g = to_grid(pet, ref, sitk.sitkBSpline, 0.0)
    m_g = sitk.Cast(sitk.Resample(sitk.Cast(mask > 0, sitk.sitkUInt8), ref, sitk.Transform(),
                                  sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), sitk.sitkUInt8)

    row = {"PatientID": pid}
    ct_ex = make_extractor(CT_BIN_WIDTH, CLASSES)
    pet_ex = make_extractor(PET_BIN_WIDTH, [c for c in CLASSES if c != "shape"])
    for k, v in ct_ex.execute(ct_g, m_g).items():
        if k.startswith("original_shape_"):
            row["shape_" + k[len("original_shape_"):]] = float(v)
        elif k.startswith("original_"):
            row["ct_" + k[len("original_"):]] = float(v)
    for k, v in pet_ex.execute(pet_g, m_g).items():
        if k.startswith("original_"):
            row["pet_" + k[len("original_"):]] = float(v)
    return row


def safe_extract(pid):
    try:
        return extract_patient(pid), None
    except Exception as e:
        return None, f"{pid}: {e!r}"


if __name__ == "__main__":
    patients = pd.read_csv(os.path.join(OUT_DIR, "task2_cohort.csv"))["PatientID"].tolist()
    if len(sys.argv) > 1:
        patients = patients[: int(sys.argv[1])]          # quick test: first N patients
    print(f"Extracting features for {len(patients)} patients with {WORKERS} workers", flush=True)
    rows, errors, t0 = [], [], time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (row, err) in enumerate(pool.map(safe_extract, patients), 1):
            if err:
                errors.append(err)
                print("  ERROR", err, flush=True)
            else:
                rows.append(row)
            if i % 25 == 0 or i == len(patients):
                el = (time.time() - t0) / 60
                print(f"  {i}/{len(patients)}  {el:.1f} min, about {el / i * (len(patients) - i):.1f} min left", flush=True)
    df = pd.DataFrame(rows)
    ct_cols = ["PatientID"] + [c for c in df if c.startswith(("shape_", "ct_"))]
    pet_cols = ["PatientID"] + [c for c in df if c.startswith(("shape_", "pet_"))]
    df.to_csv(os.path.join(OUT_DIR, "radiomic_features_all.csv"), index=False)
    df[ct_cols].to_csv(os.path.join(OUT_DIR, "features_ct.csv"), index=False)
    df[pet_cols].to_csv(os.path.join(OUT_DIR, "features_pet.csv"), index=False)
    print(f"Done: {df.shape[0]} patients, {df.shape[1] - 1} features, "
          f"{int(df.isna().sum().sum())} missing values, {len(errors)} errors")
    sys.exit(1 if errors else 0)
