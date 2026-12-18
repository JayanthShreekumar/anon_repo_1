"""Isolated graph-conditioned Moirai baseline; PIC-VAE is imported read-only."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
UNI2TS_REVISION = "ba869f3cd14e47f53e0cf87546c0b425d8df7b58"

# Do not create bytecode or dependency caches alongside PIC-VAE or in $HOME.
sys.dont_write_bytecode = True
# The environment may contain an editable install of the sibling Uni2TS repo.
# Select this isolated clone before any Uni2TS import; model.py checks its origin.
sys.path.insert(0, str(ROOT / "uni2ts" / "src"))
# Set cache locations before importing HF/plotting libraries so their artifacts
# also stay under moirai/, while experiment checkpoints/results use outputs/.
for name, directory in {
    "HF_HOME": "huggingface",
    "HF_HUB_CACHE": "huggingface/hub",
    "HUGGINGFACE_HUB_CACHE": "huggingface/hub",
    "MPLCONFIGDIR": "matplotlib",
    "TORCH_HOME": "torch",
}.items():
    os.environ[name] = str(ROOT / ".cache" / directory)
