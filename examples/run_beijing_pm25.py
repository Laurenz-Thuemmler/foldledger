"""Audit a 24-hour PM2.5 forecast design using an installed FoldLedger."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen


SOURCE_NAME = "PRSA_data_2010.1.1-2014.12.31.csv"
SOURCE_URL = f"https://archive.ics.uci.edu/ml/machine-learning-databases/00381/{SOURCE_NAME}"
SOURCE_SHA256 = "4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c"
SOURCE_SIZE = 2_010_494
BEIJING = timezone(timedelta(hours=8))
START = datetime(2010, 1, 1, tzinfo=BEIJING)
HORIZON = timedelta(hours=24)
ASSUMED_LAG = timedelta(hours=2)
YEARS = (2012, 2013, 2014)
CASES = ("purged", "chronological", "future_train", "unknown_availability")


def require_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: expected {expected!r}, got {actual!r}")


def read_source(path):
    if path is not None:
        with path.open("rb") as source:
            raw = source.read(SOURCE_SIZE + 1)
    else:
        with urlopen(SOURCE_URL, timeout=30) as source:
            raw = source.read(SOURCE_SIZE + 1)
    require_equal(len(raw), SOURCE_SIZE, "source byte length")
    require_equal(hashlib.sha256(raw).hexdigest(), SOURCE_SHA256, "source SHA-256")
    return raw.decode("ascii")


def observations(source):
    for index, record in enumerate(csv.DictReader(io.StringIO(source)), start=1):
        event = datetime(*(int(record[key]) for key in ("year", "month", "day", "hour")), tzinfo=BEIJING)
        require_equal(int(record["No"]), index, "source row number")
        require_equal(event, START + timedelta(hours=index - 1), f"hour at source row {index}")
        origin = event - HORIZON
        if record["pm2.5"] != "NA" and origin >= START:
            yield f"prsa-{index:05d}", origin, event + ASSUMED_LAG


def write_csv(path, header, records):
    with path.open("x", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def memberships(rows, year, case):
    fit = datetime(year, 1, 1, tzinfo=BEIJING)
    test_end = datetime(year, 2, 1, tzinfo=BEIJING)
    for row_id, origin, available in rows:
        if fit <= origin < test_end:
            yield year, "test", row_id
        elif origin < fit and (case in ("chronological", "future_train") or available <= fit):
            yield year, "train", row_id
        elif case == "future_train" and test_end <= origin < test_end + timedelta(days=7):
            yield year, "train", row_id


def expected_from_source(source, case):
    """Count raw target ordinals in disjoint bands, without reading any manifests."""
    records = list(csv.reader(io.StringIO(source)))[1:]
    require_equal(len(records), 43_824, "source observations")
    present = {int(record[0]) for record in records if record[5] != "NA"}
    require_equal(len(present), 41_757, "nonmissing source observations")
    eligible = present - set(range(1, 25))
    assigned = set()
    folds = []
    for fit_index in (17_521, 26_305, 35_065):
        ready = eligible.intersection(range(25, fit_index - 1))
        boundary = eligible.intersection(range(fit_index - 1, fit_index + 24))
        test = eligible.intersection(range(fit_index + 24, fit_index + 768))
        future = eligible.intersection(range(fit_index + 768, fit_index + 936))
        train = ready.copy()
        unavailable = 0
        post_fit = 0
        if case in ("chronological", "future_train"):
            train.update(boundary)
            unavailable = len(boundary)
        if case == "future_train":
            train.update(future)
            post_fit = len(future)
            unavailable += post_fit
        if case == "unknown_availability":
            unavailable = len(ready)
        assigned.update(train | test)
        folds.append((len(train), len(test), post_fit, unavailable))
    errors = sum(post_fit + unavailable for _, _, post_fit, unavailable in folds)
    summary = dict(
        folds=len(folds), input_rows=len(eligible), assigned_rows=len(assigned),
        unassigned_rows=len(eligible - assigned), memberships=sum(t + v for t, v, _, _ in folds),
        errors=errors, warnings=len(folds),
    )
    return folds, summary


def run_case(output, source, case):
    expected_folds, expected_summary = expected_from_source(source, case)
    expected_exit = int(expected_summary["errors"] > 0)
    json_path = output / f"{case}.json"
    unknown = case == "unknown_availability"
    rows_file = "rows_unknown.csv" if unknown else "rows.csv"
    membership_case = "purged" if unknown else case
    result = subprocess.run([
        sys.executable, "-I", "-m", "foldledger", "audit",
        "--rows", str(output / rows_file), "--folds", str(output / "folds.csv"),
        "--memberships", str(output / f"memberships_{membership_case}.csv"), "--group-policy", "warn",
        "--json", str(json_path), "--html", str(output / f"{case}.html"),
    ], check=False)
    require_equal(result.returncode, expected_exit, f"{case} exit")
    report = json.loads(json_path.read_bytes())
    require_equal(report["status"], "fail" if expected_exit else "pass_with_warnings", f"{case} status")
    require_equal(report["summary"], expected_summary, f"{case} summary")
    require_equal([fold["fold_id"] for fold in report["folds"]], list(map(str, YEARS)), f"{case} fold IDs")
    for fold, (train, test, post_fit, unavailable) in zip(report["folds"], expected_folds, strict=True):
        context = f"{case} / {fold['fold_id']}"
        require_equal((fold["train_rows"], fold["test_rows"]), (train, test), f"{context} role sizes")
        require_equal({key: value["count"] for key, value in fold["checks"].items()}, {
            "test_before_fit": 0, "train_not_before_fit": post_fit, "train_label_unavailable": unavailable,
            "train_features_unavailable": 0, "test_features_unavailable": 0, "group_overlap": 1,
        }, f"{context} check counts")
        print(f"{context}: {train} train, {test} test, {post_fit} post-fit train, {unavailable} unavailable labels")
    print(f"{case}: {report['status']} · {expected_summary['errors']} errors · exit {expected_exit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the source, manifests and reports")
    parser.add_argument("--source", type=Path, help="use a local copy of the exact pinned UCI CSV")
    args = parser.parse_args()
    try:
        source = read_source(args.source)
        rows = list(observations(source))
        args.output.mkdir()
        with (args.output / SOURCE_NAME).open("xb") as output:
            output.write(source.encode("ascii"))
        row_header = ("row_id", "group_id", "prediction_at", "features_available_at", "label_available_at")
        for filename, unknown in (("rows.csv", False), ("rows_unknown.csv", True)):
            write_csv(args.output / filename, row_header, (
                (row_id, "beijing-us-embassy", origin.isoformat(), START.isoformat(),
                 "" if unknown else available.isoformat()) for row_id, origin, available in rows
            ))
        write_csv(args.output / "folds.csv", ("fold_id", "fit_at"), (
            (year, datetime(year, 1, 1, tzinfo=BEIJING).isoformat()) for year in YEARS
        ))
        for case in CASES:
            if case != "unknown_availability":
                write_csv(args.output / f"memberships_{case}.csv", ("fold_id", "role", "row_id"), (
                    membership for year in YEARS for membership in memberships(rows, year, case)
                ))
            run_case(args.output, source, case)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Beijing PM2.5 case: {exc}\n")


if __name__ == "__main__":
    main()
