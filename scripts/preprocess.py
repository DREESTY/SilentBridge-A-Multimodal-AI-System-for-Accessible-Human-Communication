"""Turn downloaded archives into training arrays.

    python scripts/preprocess.py sign
    python scripts/preprocess.py lip --speakers 1 2 3 4

Extra arguments go to the underlying module (see its --help).
"""

import subprocess
import sys
from pathlib import Path

MODULES = {
    "sign": "app.ml.sign.datasets.include",
    "lip": "app.ml.lipreading.datasets.grid",
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        raise SystemExit(__doc__)
    command = [sys.executable, "-m", MODULES[sys.argv[1]], *sys.argv[2:]]
    sys.exit(
        subprocess.call(command, cwd=Path(__file__).resolve().parents[1] / "backend")
    )
