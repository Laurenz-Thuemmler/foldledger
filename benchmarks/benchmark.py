"""Measure end-to-end CLI latency on deterministic synthetic manifests."""

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


PREVIOUS = "2025-03-31T09:00:00Z"
FIT = "2025-04-01T09:00:00Z"
LATER = "2025-04-02T09:00:00Z"
GROUP_COUNT = 1_000
TRAIN_SIZE_DIVISOR = 2


def fixture(directory, row_count, fold_count):
    half = row_count // TRAIN_SIZE_DIVISOR
    with (directory / "rows.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("row_id", "group_id", "prediction_at", "features_available_at", "label_available_at"))
        for index in range(half):
            group = f"g-{index % GROUP_COUNT:04}"
            writer.writerow((f"train-{index:09}", group, PREVIOUS, PREVIOUS, "" if index % 17 == 0 else FIT))
            writer.writerow((f"test-{index:09}", group, FIT, LATER if index % 11 == 0 else FIT, ""))
    with (directory / "folds.csv").open("w", encoding="utf-8", newline="") as fold_file, (
        directory / "memberships.csv"
    ).open("w", encoding="utf-8", newline="") as member_file:
        fold_writer = csv.writer(fold_file)
        fold_writer.writerow(("fold_id", "fit_at"))
        member_writer = csv.writer(member_file)
        member_writer.writerow(("fold_id", "role", "row_id"))
        for number in range(fold_count):
            fold_id = f"fold-{number:04}"
            fold_writer.writerow((fold_id, FIT))
            for index in range(half):
                member_writer.writerow((fold_id, "train", f"train-{index:09}"))
                member_writer.writerow((fold_id, "test", f"test-{index:09}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000, help="positive even row count")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.rows, args.folds, args.repeats) < 1 or args.rows % 2:
        parser.error("supply positive counts and an even --rows value")
    half = args.rows // 2
    expected = args.folds * ((half + 16) // 17 + (half + 10) // 11 + min(half, GROUP_COUNT))
    with tempfile.TemporaryDirectory(prefix="foldledger-bench-") as temporary:
        directory = Path(temporary)
        fixture(directory, args.rows, args.folds)
        names = ("rows", "folds", "memberships")
        command = [sys.executable, "-m", "foldledger", "audit", "--witness-limit", "10"]
        for name in names:
            command.extend((f"--{name}", str(directory / f"{name}.csv")))
        input_bytes = sum((directory / f"{name}.csv").stat().st_size for name in names)
        samples = []
        for index in range(args.repeats + 1):
            start = time.perf_counter()
            result = subprocess.run(command, capture_output=True, check=False)
            elapsed = time.perf_counter() - start
            if result.returncode != 1 or json.loads(result.stdout)["summary"]["errors"] != expected:
                raise SystemExit(f"unexpected benchmark result: exit {result.returncode}, {result.stderr!r}")
            if index:
                samples.append(elapsed)
    median = statistics.median(samples)
    print(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(),
        "rows": args.rows, "folds": args.folds, "memberships": args.rows * args.folds,
        "input_bytes": input_bytes, "errors": expected, "json_bytes": len(result.stdout),
        "warmups": 1, "trials_seconds": [round(value, 6) for value in samples],
        "median_seconds": round(median, 6), "min_seconds": round(min(samples), 6),
        "max_seconds": round(max(samples), 6),
        "memberships_per_second_at_median": round(args.rows * args.folds / median),
    }, indent=2))


if __name__ == "__main__":
    main()
