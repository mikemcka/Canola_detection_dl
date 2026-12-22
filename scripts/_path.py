"""Makes the canola_seg package importable when a script is run from any folder."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
