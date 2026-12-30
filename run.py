"""Command-line entry for the isolated course project."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    "prepare": ["prepare.py"],
    "eda": ["eda.py"],
    "fit": [
        "trees.py",
        "information.py",
        "train.py GRU",
        "train.py LSTM",
        "train.py Transformer",
        "robustness.py",
        "seeds.py LSTM",
        "seeds.py Transformer",
        "seeds.py ExtraTrees",
    ],
    "score": ["analysis.py", "checks.py", "contrasts.py"],
    "audit": ["audit_extra.py", "cleaning_audit.py", "daylight.py"],
    "figures": ["paper_plots.py"],
    "test": ["-m unittest discover -s tests -v"],
    "verify": ["verify.py"],
}


def main():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", *STAGES])
    stage = parser.parse_args().stage
    for folder in ("results", "out", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)
    if stage in ("prepare", "all") and not (ROOT / "data/grid.csv.gz").is_file():
        parser.error("Missing data/grid.csv.gz. See data/README.md.")
    for key in [k for k in STAGES if k != "verify"] if stage == "all" else [stage]:
        for command in STAGES[key]:
            print("Running", command, flush=True)
            subprocess.run([sys.executable, *command.split()], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
