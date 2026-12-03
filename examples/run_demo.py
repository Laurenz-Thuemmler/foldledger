"""Run the synthetic claims audit using only an installed FoldLedger."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for new reports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    for name, expected in (("candidate", 1), ("repaired", 0)):
        json_path = args.output / f"{name}.json"
        result = subprocess.run([
            sys.executable, "-m", "foldledger", "audit",
            "--rows", str(here / "rows.csv"),
            "--folds", str(here / "folds.csv"),
            "--memberships", str(here / f"memberships_{name}.csv"),
            "--json", str(json_path), "--html", str(args.output / f"{name}.html"),
        ], check=False)
        if result.returncode != expected:
            raise SystemExit(f"{name}: expected exit {expected}, got {result.returncode}")
        report = json.loads(json_path.read_bytes())
        print(f"{name}: {report['status']} · {report['summary']['errors']} errors · exit {result.returncode}")


if __name__ == "__main__":
    main()
