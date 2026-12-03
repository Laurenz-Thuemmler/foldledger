import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from foldledger.manifest import ContractError, load_manifest


HERE = Path(__file__).resolve().parents[1]
FIT = "2025-04-01T09:00:00Z"
EARLY = "2025-03-31T09:00:00Z"
ROWS = ["row_id,group_id,prediction_at,features_available_at,label_available_at",
        f"alpha,shared,{EARLY},{EARLY},{FIT}", f"beta,shared,{FIT},{FIT},"]
FOLDS = ["fold_id,fit_at", f"one,{FIT}"]
MEMBERSHIPS = ["fold_id,role,row_id", "one,train,alpha", "one,test,beta"]


class CLIContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [self.directory / name for name in ("rows.csv", "folds.csv", "members.csv")]
        self.write()

    def write(self, rows=ROWS, folds=FOLDS, memberships=MEMBERSHIPS, separator="\n", encoding="utf-8"):
        for path, records in zip(self.paths, (rows, folds, memberships)):
            path.write_bytes((separator.join(records) + separator).encode(encoding))

    def run_cli(self, *extra, seed="17", paths=None):
        rows, folds, memberships = paths or self.paths
        return subprocess.run([
            sys.executable, "-m", "foldledger", "audit", "--rows", str(rows), "--folds", str(folds),
            "--memberships", str(memberships), *map(str, extra),
        ], capture_output=True, env={**os.environ, "PYTHONHASHSEED": seed}, check=False)

    def test_policy_exit_codes_counts_and_zero_witnesses(self):
        for policy, expected_status, code, count in (("forbid", "fail", 1, 1), ("warn", "pass_with_warnings", 0, 1),
                                                      ("allow", "pass", 0, None)):
            with self.subTest(policy=policy):
                result = self.run_cli("--group-policy", policy, "--witness-limit", "0")
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(result.stderr, b"")
                report = json.loads(result.stdout)
                self.assertEqual(report["status"], expected_status)
                checks = report["folds"][0]["checks"]
                self.assertEqual(checks["group_overlap"]["count"], count)
                self.assertEqual(checks["group_overlap"]["omitted_witnesses"], count or 0)
                self.assertEqual(checks["group_overlap"]["witnesses"], [])
                self.assertTrue(all(check["count"] == 0 for rule, check in checks.items() if rule != "group_overlap"))

    def test_reports_are_byte_stable_under_csv_order_offset_and_hash_seed(self):
        first = self.directory / "first.html"
        second = self.directory / "second.html"
        paths = [HERE / "examples" / name for name in ("rows.csv", "folds.csv", "memberships_candidate.csv")]
        original = [path.read_text(encoding="utf-8").splitlines() for path in paths]
        run_a = self.run_cli("--html", first, seed="1", paths=paths)
        permuted = [[records[0], *records[:0:-1]] for records in original]
        self.write(*permuted, separator="\r\n", encoding="utf-8-sig")
        modified = self.paths[1].read_text(encoding="utf-8").replace(FIT, "2025-04-01T11:00:00+02:00")
        self.paths[1].write_bytes(modified.rstrip("\n").encode())
        run_b = self.run_cli("--html", second, seed="712")
        self.assertEqual((run_a.returncode, run_b.returncode), (1, 1))
        self.assertEqual(run_a.stdout, run_b.stdout)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_strict_csv_and_join_contract(self):
        cases = {
            "wrong header": (0, ["prediction_at,row_id,group_id,features_available_at,label_available_at", *ROWS[1:]], "exact header"),
            "duplicate header field": (0, [ROWS[0].replace("group_id", "row_id"), *ROWS[1:]], "exact header"),
            "empty input": (0, [], "missing CSV header"),
            "bad quote": (0, [ROWS[0], ROWS[1].replace("alpha", 'al"pha'), ROWS[2]], "malformed CSV"),
            "multiline field": (0, [ROWS[0], ROWS[1].replace("alpha", '"al\npha"'), ROWS[2]], "malformed CSV"),
            "extra field": (0, [*ROWS, ROWS[1] + ",extra"], "expected 5 fields"),
            "short record": (0, [*ROWS, "row,group"], "expected 5 fields"),
            "blank line": (0, [*ROWS, ""], "malformed CSV"),
            "oversize": (0, [*ROWS, "x" * 8193], "record exceeds"),
            "duplicate row": (0, [*ROWS, ROWS[1]], "duplicate row_id"),
            "blank group": (0, [ROWS[0], ROWS[1].replace("shared", ""), ROWS[2]], "group_id"),
            "edge whitespace": (0, [ROWS[0], ROWS[1].replace("alpha", " alpha"), ROWS[2]], "row_id"),
            "control character": (0, [ROWS[0], ROWS[1].replace("alpha", "al\x00pha"), ROWS[2]], "row_id"),
            "duplicate fold": (1, [*FOLDS, FOLDS[1]], "duplicate fold_id"),
            "no folds": (1, FOLDS[:1], "at least one fold"),
            "unknown id": (2, [*MEMBERSHIPS, "one,train,no-such-row"], "unknown row_id"),
            "unknown fold": (2, [*MEMBERSHIPS, "other,train,alpha"], "unknown fold_id"),
            "role spelling": (2, [*MEMBERSHIPS, "one,Train,alpha"], "role must be"),
            "duplicate assignment": (2, [*MEMBERSHIPS, MEMBERSHIPS[1]], "duplicate membership"),
            "conflicting assignment": (2, [*MEMBERSHIPS, "one,test,alpha"], "both train and test"),
            "empty test": (2, MEMBERSHIPS[:2], "nonempty"),
        }
        for label, (index, records, message) in cases.items():
            with self.subTest(label=label):
                self.write()
                self.paths[index].write_bytes(("\n".join(records) + "\n").encode() if records else b"")
                with self.assertRaisesRegex(ContractError, message):
                    load_manifest(*self.paths)
        self.write()
        self.paths[0].write_bytes(b"\xff")
        with self.assertRaisesRegex(ContractError, "invalid UTF-8"):
            load_manifest(*self.paths)

    def test_rejects_ambiguous_out_of_range_and_overprecise_timestamps(self):
        for bad in ("2025-04-01", "2025-04-01T09:00:00", "2025-04-01t09:00:00z", "2025-02-29T01:00:00Z",
                    "2025-04-01T09:00:60Z", "2025-04-01T09:00:00-00:00", "2025-04-01T09:00:00+1260",
                    "2025-04-01T09:00:00+12:60", "2025-04-01T09:00:00.0000001Z", "0001-01-01T00:00:00+01:00",
                    "9999-12-31T23:59:59-01:00", " 2025-04-01T09:00:00Z"):
            with self.subTest(timestamp=bad):
                self.write(folds=[FOLDS[0], f"one,{bad}"])
                with self.assertRaisesRegex(ContractError, "fit_at must be a valid timestamp"):
                    load_manifest(*self.paths)

    def test_output_errors_do_not_clobber_and_invalid_input_produces_no_reports(self):
        output = self.directory / "output.json"
        html = self.directory / "report.html"
        self.write(memberships=MEMBERSHIPS[:2])
        invalid = self.run_cli("--json", output, "--html", html)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn(b"nonempty", invalid.stderr)
        self.assertEqual(invalid.stdout, b"")
        self.assertFalse(output.exists() or html.exists())
        self.write()
        self.assertEqual(self.run_cli("--json", output, "--html", output).returncode, 2)
        output.write_bytes(b"keep")
        self.assertEqual(self.run_cli("--json", output, "--html", html).returncode, 2)
        self.assertEqual(output.read_bytes(), b"keep")
        self.assertFalse(html.exists())
        output.unlink()
        self.assertEqual(self.run_cli("--witness-limit", "10001").returncode, 2)
        self.paths[0].unlink()
        missing = self.run_cli()
        self.assertEqual(missing.returncode, 2)
        self.assertNotIn(b"Traceback", missing.stderr)

    def test_dangling_output_symlink_is_not_followed(self):
        output = self.directory / "output.json"
        destination = self.directory / "nonexistent"
        try:
            output.symlink_to(destination)
        except (OSError, NotImplementedError):
            self.skipTest("test filesystem does not permit symlink creation")
        self.assertEqual(self.run_cli("--json", output).returncode, 2)
        self.assertTrue(output.is_symlink())
        self.assertFalse(destination.exists())

    def test_html_escapes_ids_and_quoted_csv_roundtrips(self):
        row_id = '<img src="bad">,é'
        group_id = "garage<&"
        fold_id = "<script>alert(1)</script>"
        records = (
            [ROWS[0].split(","), [row_id, group_id, EARLY, EARLY, ""], ["beta", group_id, FIT, FIT, ""]],
            [FOLDS[0].split(","), [fold_id, FIT]],
            [MEMBERSHIPS[0].split(","), [fold_id, "train", row_id], [fold_id, "test", "beta"]],
        )
        for path, data in zip(self.paths, records):
            output = io.StringIO(newline="")
            csv.writer(output).writerows(data)
            path.write_bytes(output.getvalue().encode())
        html_path = self.directory / "report.html"
        json_path = self.directory / "report.json"
        result = self.run_cli("--html", html_path, "--json", json_path)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, b"")
        report = json.loads(json_path.read_bytes())
        checks = report["folds"][0]["checks"]
        self.assertEqual(checks["group_overlap"]["witnesses"][0]["train_row_id"], row_id)
        self.assertIsNone(checks["train_label_unavailable"]["witnesses"][0]["observed_at"])
        markup = html_path.read_text(encoding="utf-8")
        for unescaped in ("<img", "<script", "garage<&"):
            self.assertNotIn(unescaped, markup)
        self.assertIn("&lt;img src=&quot;bad&quot;&gt;,é", markup)
        self.assertIn("Unknown", markup)

    def test_worked_example_expected_findings(self):
        paths = [HERE / "examples" / name for name in ("rows.csv", "folds.csv", "memberships_candidate.csv")]
        candidate = self.run_cli(paths=paths)
        repaired = self.run_cli(paths=[*paths[:2], HERE / "examples" / "memberships_repaired.csv"])
        self.assertEqual((candidate.returncode, repaired.returncode), (1, 0))
        report = json.loads(candidate.stdout)
        self.assertEqual(report["summary"], dict(folds=2, input_rows=12, assigned_rows=11,
                                                unassigned_rows=1, memberships=14, errors=9, warnings=0))
        april, may = [fold["checks"] for fold in report["folds"]]
        self.assertEqual({key: check["count"] for key, check in april.items()}, {
            "test_before_fit": 1, "train_not_before_fit": 1, "train_label_unavailable": 3,
            "train_features_unavailable": 2, "test_features_unavailable": 1, "group_overlap": 1,
        })
        self.assertTrue(all(check["count"] == 0 for check in may.values()))
        self.assertEqual(json.loads(repaired.stdout)["summary"]["errors"], 0)
