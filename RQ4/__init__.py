"""Inference-only PIC-VAE gate ablation; existing model code is imported read-only."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.dont_write_bytecode = True
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
