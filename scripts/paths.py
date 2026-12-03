"""
Folder settings shared by every step.

DATA_DIR : the HECKTOR 2025 training data folder (one sub-folder per patient,
           plus HECKTOR_2025_Training_EHR_with_Data_Dictionary.xlsx).
OUT_DIR  : where every step writes its results.

Set them with the environment variables HECKTOR_DATA and HECKTOR_OUT,
or leave the defaults (./data and ./outputs next to this repository's README).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HECKTOR_DATA", os.path.join(ROOT, "data"))
OUT_DIR = os.environ.get("HECKTOR_OUT", os.path.join(ROOT, "outputs"))
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
