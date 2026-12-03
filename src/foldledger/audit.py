"""Deterministic exact counts with bounded constructive witnesses."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from heapq import nsmallest
from operator import attrgetter
from typing import Any, Callable

from .manifest import Fold, Row, utc_text


RULES = {
    "test_before_fit": "Test prediction predates the fold fit.",
    "train_not_before_fit": "Training prediction is at or after the fold fit.",
    "train_label_unavailable": "Training label is unknown or becomes available after the fold fit.",
    "train_features_unavailable": "Training features arrive after the row prediction or the fold fit.",
    "test_features_unavailable": "Test features arrive after the row prediction.",
    "group_overlap": "The same group appears in both roles in the fold.",
}
GROUP_POLICIES = ("forbid", "warn", "allow")
Report = dict[str, Any]


@dataclass(slots=True)
class _Bucket:
    limit: int
    count: int = 0
    witnesses: list[dict] = field(default_factory=list)

    def record(self, witness: Callable, *args: Any) -> None:
        self.count += 1
        if len(self.witnesses) < self.limit:
            self.witnesses.append(witness(*args))


def _time_witness(row: Row, observed_field: str, cutoff_field: str, cutoff: datetime) -> dict:
    observed = getattr(row, observed_field)
    return {
        "row_id": row.row_id,
        "observed_field": observed_field,
        "observed_at": utc_text(observed) if observed is not None else None,
        "cutoff_field": cutoff_field,
        "cutoff_at": utc_text(cutoff),
    }


def _groups(rows: list[Row]) -> tuple[Counter[str], dict[str, str]]:
    counts: Counter[str] = Counter()
    first = {}
    for row in rows:
        counts[row.group_id] += 1
        first.setdefault(row.group_id, row.row_id)
    return counts, first


def _audit_fold(fold_id: str, fold: Fold, group_policy: str, limit: int) -> Report:
    buckets = {code: _Bucket(limit) for code in RULES}
    train = sorted(fold.train, key=attrgetter("row_id"))
    test = sorted(fold.test, key=attrgetter("row_id"))
    fit = fold.fit_at
    for row in train:
        if row.prediction_at >= fit:
            buckets["train_not_before_fit"].record(_time_witness, row, "prediction_at", "fit_at", fit)
        if row.label_available_at is None or row.label_available_at > fit:
            buckets["train_label_unavailable"].record(
                _time_witness, row, "label_available_at", "fit_at", fit
            )
        cutoff_field, cutoff = (
            ("prediction_at", row.prediction_at) if row.prediction_at <= fit else ("fit_at", fit)
        )
        if row.features_available_at > cutoff:
            buckets["train_features_unavailable"].record(
                _time_witness, row, "features_available_at", cutoff_field, cutoff
            )
    for row in test:
        if row.prediction_at < fit:
            buckets["test_before_fit"].record(_time_witness, row, "prediction_at", "fit_at", fit)
        if row.features_available_at > row.prediction_at:
            buckets["test_features_unavailable"].record(
                _time_witness, row, "features_available_at", "prediction_at", row.prediction_at
            )

    if group_policy != "allow":
        train_counts, train_first = _groups(train)
        test_counts, test_first = _groups(test)
        overlap = train_counts.keys() & test_counts.keys()
        group_bucket = buckets["group_overlap"]
        group_bucket.count = len(overlap)
        group_bucket.witnesses = [
            {
                "group_id": group_id,
                "train_row_id": train_first[group_id],
                "test_row_id": test_first[group_id],
                "train_rows": train_counts[group_id],
                "test_rows": test_counts[group_id],
            }
            for group_id in nsmallest(limit, overlap)
        ]

    checks = {}
    for code, bucket in buckets.items():
        severity = "error"
        if code == "group_overlap" and group_policy != "forbid":
            severity = "warning" if group_policy == "warn" else "skipped"
        checks[code] = {
            "severity": severity,
            "count": bucket.count if severity != "skipped" else None,
            "omitted_witnesses": bucket.count - len(bucket.witnesses),
            "witnesses": bucket.witnesses,
        }
    return {
        "fold_id": fold_id,
        "fit_at": utc_text(fit),
        "train_rows": len(train),
        "test_rows": len(test),
        "checks": checks,
    }


def audit(rows_count: int, folds: dict[str, Fold], group_policy: str, witness_limit: int) -> Report:
    """Audit a validated manifest. Counts are per fold and check, not unique rows."""
    fold_reports = [
        _audit_fold(fold_id, folds[fold_id], group_policy, witness_limit) for fold_id in sorted(folds)
    ]
    totals = {"error": 0, "warning": 0}
    for fold in fold_reports:
        for check in fold["checks"].values():
            if check["severity"] != "skipped":
                totals[check["severity"]] += check["count"]
    assigned = {row.row_id for fold in folds.values() for role in (fold.train, fold.test) for row in role}
    return {
        "schema_version": 1,
        "status": "fail" if totals["error"] else "pass_with_warnings" if totals["warning"] else "pass",
        "group_policy": group_policy,
        "witness_limit": witness_limit,
        "summary": {
            "folds": len(fold_reports),
            "input_rows": rows_count,
            "assigned_rows": len(assigned),
            "unassigned_rows": rows_count - len(assigned),
            "memberships": sum(fold["train_rows"] + fold["test_rows"] for fold in fold_reports),
            "errors": totals["error"],
            "warnings": totals["warning"],
        },
        "folds": fold_reports,
    }
