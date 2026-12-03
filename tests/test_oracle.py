"""Clock-sweep and Cartesian-product oracle, independent of audit internals."""

import itertools
import random
import unittest
from datetime import datetime, timedelta, timezone

from foldledger.audit import audit
from foldledger.manifest import Fold, Row


ORIGIN = datetime(2025, 1, 1, tzinfo=timezone.utc)
CLOCK = range(3)
POLICIES = ("forbid", "warn", "allow")


def tick(index):
    return ORIGIN + timedelta(microseconds=index)


def stamp(index):
    return tick(index).strftime("%Y-%m-%dT%H:%M:%S.%fZ") if index is not None else None


def reference(fit, train, test, policy, limit):
    checks = {name: [] for name in (
        "test_before_fit", "train_not_before_fit", "train_label_unavailable",
        "train_features_unavailable", "test_features_unavailable", "group_overlap",
    )}

    def add(name, row_id, observed_field, value, cutoff_field, cutoff):
        checks[name].append(dict(row_id=row_id, observed_field=observed_field,
                                 observed_at=stamp(value), cutoff_field=cutoff_field, cutoff_at=stamp(cutoff)))

    history = set()
    visible_features = set()
    visible_labels = set()
    fixed_model = False
    for time in CLOCK:
        visible_features.update(row_id for row_id, group, prediction, feature, label in train + test if feature == time)
        visible_labels.update(row_id for row_id, group, prediction, feature, label in train if label == time)
        if time == fit:
            fixed_model = True
            for row_id, group, prediction, feature, label in train:
                if row_id not in history:
                    add("train_not_before_fit", row_id, "prediction_at", prediction, "fit_at", fit)
                if row_id not in visible_labels:
                    add("train_label_unavailable", row_id, "label_available_at", label, "fit_at", fit)
                if row_id not in visible_features and prediction not in range(time + 1):
                    add("train_features_unavailable", row_id, "features_available_at", feature, "fit_at", fit)

        for row_id, group, prediction, feature, label in train:
            if prediction == time:
                history.add(row_id)
                if row_id not in visible_features and time in range(fit + 1):
                    add("train_features_unavailable", row_id, "features_available_at", feature, "prediction_at", time)
        for row_id, group, prediction, feature, label in test:
            if prediction == time:
                if not fixed_model:
                    add("test_before_fit", row_id, "prediction_at", prediction, "fit_at", fit)
                if row_id not in visible_features:
                    add("test_features_unavailable", row_id, "features_available_at", feature, "prediction_at", time)

    pairs = sorted((left[1], left[0], right[0]) for left in train for right in test if left[1] == right[1])
    for group, matches in itertools.groupby(pairs, key=lambda pair: pair[0]):
        matches = list(matches)
        checks["group_overlap"].append(dict(group_id=group, train_row_id=matches[0][1],
                                            test_row_id=matches[0][2], train_rows=len({pair[1] for pair in matches}),
                                            test_rows=len({pair[2] for pair in matches})))
    expected = {}
    for name, findings in checks.items():
        severity = "error"
        if name == "group_overlap":
            if policy == "allow":
                expected[name] = dict(severity="skipped", count=None, omitted_witnesses=0, witnesses=[])
                continue
            if policy == "warn":
                severity = "warning"
        findings.sort(key=lambda item: item.get("row_id", item.get("group_id")))
        expected[name] = dict(severity=severity, count=len(findings),
                              omitted_witnesses=max(0, len(findings) - limit), witnesses=findings[:limit])
    return expected


def make_fold(fit, train, test):
    def make_rows(role):
        return [Row(row, group, tick(pred), tick(feat), None if label is None else tick(label))
                for row, group, pred, feat, label in role]

    return Fold(tick(fit), make_rows(train), make_rows(test))


class OracleTests(unittest.TestCase):
    def test_exhaustive_two_row_clock(self):
        for fit, train_pred, train_feat, test_pred, test_feat in itertools.product(CLOCK, repeat=5):
            for label, test_group, policy in itertools.product((*CLOCK, None), ("A", "B"), POLICIES):
                train = [("train", "A", train_pred, train_feat, label)]
                test = [("test", test_group, test_pred, test_feat, None)]
                report = audit(2, {"fold": make_fold(fit, train, test)}, policy, 1)
                self.assertEqual(report["folds"][0]["checks"], reference(fit, train, test, policy, 1),
                                 (fit, train, test, policy))

    def test_seeded_multi_fold_oracle_permutation_and_cap(self):
        rng = random.Random(71291)
        for _ in range(250):
            rows = [(f"row-{index:02}", rng.choice("ABC"), rng.choice(CLOCK), rng.choice(CLOCK),
                     rng.choice((*CLOCK, None))) for index in range(rng.randrange(4, 22))]
            specs = {}
            for fold_id in ("02", "01", "03"):
                selected = rng.sample(rows, rng.randrange(2, len(rows) + 1))
                cut = rng.randrange(1, len(selected))
                specs[fold_id] = (rng.choice(CLOCK), selected[:cut], selected[cut:])
            folds = {name: make_fold(*spec) for name, spec in specs.items()}
            permuted = {name: Fold(fold.fit_at, fold.train[::-1], fold.test[::-1])
                        for name, fold in reversed(list(folds.items()))}
            for policy, limit in itertools.product(POLICIES, (0, 1, 100)):
                report = audit(len(rows), folds, policy, limit)
                self.assertEqual(report, audit(len(rows), permuted, policy, limit))
                expect = {name: reference(*spec, policy, limit) for name, spec in specs.items()}
                actual = {fold["fold_id"]: fold["checks"] for fold in report["folds"]}
                self.assertEqual(actual, expect)
                counts = [(finding["severity"], finding["count"]) for fold in expect.values()
                          for finding in fold.values() if finding["count"] is not None]
                errors = sum(count for severity, count in counts if severity == "error")
                warnings = sum(count for severity, count in counts if severity == "warning")
                assigned = {row[0] for _, train, test in specs.values() for row in train + test}
                self.assertEqual(report["summary"], dict(folds=3, input_rows=len(rows), assigned_rows=len(assigned),
                                                         unassigned_rows=len(rows) - len(assigned),
                                                         memberships=sum(len(train) + len(test)
                                                                         for _, train, test in specs.values()),
                                                         errors=errors, warnings=warnings))
                self.assertEqual(report["status"], "fail" if errors else "pass_with_warnings" if warnings else "pass")
