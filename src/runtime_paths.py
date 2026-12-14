"""Find models, calibration and the launcher in a checkout or colcon install."""

from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent if MODULE_DIR.name == "src" else MODULE_DIR
