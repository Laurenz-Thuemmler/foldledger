# FoldLedger

FoldLedger audits the train/test assignments you **actually used** for fixed-fit, forward-in-time ML evaluation. It checks whether training rows, labels, and features were available at the relevant decision times, and whether groups cross the fold boundary. It returns exact counts and reproducible row-level counterexamples. It does not generate folds, fit models, or inspect feature values.

## Quick start

Use Python 3.11 or newer. The CLI has no runtime dependencies.

```sh
python -m pip install .
python examples/run_demo.py demo-reports
```

The demo needs no network or data download once FoldLedger is installed. To run it straight from a source checkout without installing, use `PYTHONPATH=src python examples/run_demo.py demo-reports` on POSIX. To install a built wheel offline: `python -m pip install --no-index --no-deps dist/foldledger-1.0.0-py3-none-any.whl`.

Audit your own split export:

```sh
foldledger audit --rows rows.csv --folds folds.csv --memberships memberships.csv \
  --group-policy forbid --witness-limit 10 --html report.html --json report.json
```

| Exit | Meaning |
| ---: | --- |
| `0` | Audit completed with no errors; may include warnings. |
| `1` | Audit completed and found at least one error. Reports are still produced. |
| `2` | Invalid arguments/input or I/O failure; do not treat as an audit result. |

JSON goes to stdout unless `--json` is provided. HTML is optional and opens locally without scripts, fonts, or other network requests. Report paths must be new files in existing directories on a filesystem supporting hard links. Each report file is published whole without overwriting; the two outputs are not a transaction if an I/O failure occurs. Use a fresh output directory for repeated demo runs.

## Input contract

Headers and their order are exact. File names are arbitrary.

| CSV | Header | Meaning |
| --- | --- | --- |
| Rows | `row_id,group_id,prediction_at,features_available_at,label_available_at` | One record per unique row ID. |
| Folds | `fold_id,fit_at` | One record per unique fold ID; at least one fold. `fit_at` is the actual information cutoff when the fixed model is fit and ready for scoring. |
| Memberships | `fold_id,role,row_id` | One record per `(fold_id, row_id)`; role is exactly `train` or `test`. Both roles must be nonempty in each fold. |

- UTF-8 with optional initial BOM; LF or CRLF; final terminator optional. Comma CSV with standard double-quote escaping. No blank records, multiline fields, comments, extra columns, or missing columns. Limit: 8,192 decoded characters per record, excluding its terminator.
- IDs are 1–256 printable characters, case-sensitive, with no leading/trailing whitespace or Unicode normalization. Every row has a group, even in `allow` mode. Use stable pseudonymous IDs when sharing reports.
- Timestamps have the form `YYYY-MM-DDTHH:MM:SS[.ffffff]Z` or end in a signed `±HH:MM` UTC offset. Fractions use 1–6 digits. Naive timestamps, leap seconds, and `-00:00` (unknown offset) are rejected. Comparisons use normalized UTC instants.
- `prediction_at` is when that example would be scored, including on historical training examples. `features_available_at` is the latest point-in-time availability among all values in the **actual** feature vector (including source, ingestion, and materialization delays). It cannot be blank. Do not substitute event time, extract time, or a guessed timestamp for missing metadata.
- `label_available_at` is when the actual label/version used could first be known. Blank means unknown and blocks any fold that trains on that row. Labels are not checked for test-only use: subsequent outcomes are expected for retrospective evaluation. Label/feature timestamps are not required to be chronologically after the prediction (not every task forecasts a new outcome).
- All references must resolve. Duplicate assignments and simultaneous train/test assignment of the same row in one fold are invalid input. A row may recur across folds, including transitioning from test to train. Unassigned rows are validated but not audited; their count is reported.

## What a pass means

One model per fold, no refitting between test predictions. Choose an actual fit cutoff rather than using the earliest test timestamp as a proxy. If the clock cannot resolve event ordering, represent that uncertainty conservatively rather than relying on assumed tie order.

| Check | Finding predicate | Count unit |
| --- | --- | --- |
| `test_before_fit` | Test `prediction_at < fit_at` | Test row |
| `train_not_before_fit` | Train `prediction_at >= fit_at` | Train row |
| `train_label_unavailable` | Train label time is unknown or `label_available_at > fit_at` | Train row |
| `train_features_unavailable` | Train `features_available_at > min(prediction_at, fit_at)` | Train row |
| `test_features_unavailable` | Test `features_available_at > prediction_at` | Test row |
| `group_overlap` | A `group_id` occurs in both roles in the same fold | Distinct group |

The training prediction horizon is strictly before fit; scoring may start at fit. Availability exactly at a relevant cutoff is accepted (assumed usable at that instant). A test feature need not be available at training time, only at the row's scoring time. A training feature must be historically valid at its own prediction time, not merely reconstructible at fit time.

**Group policy is a deployment choice.** `forbid` (default) treats overlap as an error, suitable for an unseen-entity evaluation. `warn` reports overlap without failing on it, useful for monitoring a known-entity forecast. `allow` skips the group check and returns a null group count, not zero. No group policy suppresses time checks.

**Scope:** A pass certifies only the predicates above on the supplied metadata and memberships. It does not validate data lineage, training-only fitting of preprocessors, overlap among differently named entities, label-window purging beyond declared availability, test labels used for tuning, or sample representativeness. It cannot detect fabricated or incomplete provenance. Compare the intended deployment policy before changing a split; moving rows may change the evaluation population. FoldLedger makes no novelty claim about these checks.

## Worked example: delayed insurance claims

This offline fixture is synthetic. The task is to score claims at intake, with targets finalized by later adjudication. April and May each use a single fixed model. The April candidate has **9 errors**; May passes. Row-level witnesses identify the repairs:

| Evidence | Repair in the example |
| --- | --- |
| `claim-102` and `claim-103` are not adjudicated by April fit; `claim-105` has unknown label availability. | Exclude them from April training. `claim-103` also has a post-fit prediction and post-fit features. |
| `claim-104` uses a supplement received after intake. `claim-201` similarly uses post-intake features in test. | Use the corresponding point-in-time `-asof` feature rows, not edited timestamps. |
| `claim-203` was scored before April fit. | Remove it from that evaluation window. |
| April train `claim-101` and test `claim-201` share `garage-north`. | Keep the test garage held out for the unseen-garage policy. |

The repaired manifest yields **0 errors**. May may train on April test rows `claim-201-asof` and `claim-202`: the declared outcomes are available by May fit and the May test garages are distinct. April and May retain 2 test rows each after repair; that is a changed April population, not a comparable estimate of model accuracy. The fixture contains provenance metadata, not real claims or an estimator.

## Real-data case: Beijing PM2.5 forecasting

The [Beijing case study](docs/beijing-pm25.md) uses a SHA-256-pinned UCI dataset of real hourly observations. With the same January test rows in each comparison, it shows why a chronological split can still train on unavailable 24-hour-ahead targets, and why a pass under assumed availability is not proof of historical availability. Run `python examples/run_beijing_pm25.py beijing-reports` after installing FoldLedger; see the case study for offline replay.

## Relation to scikit-learn

Checked against the official stable API pages on November 30, 2026 (displayed version 1.9.1):

- [`GroupKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) creates folds with disjoint groups and places each group in a test fold exactly once. That is a different guarantee from having a forward fit cutoff. FoldLedger's `forbid` audits disjointness **within each supplied fold**; it neither enforces once-only test coverage across folds nor constructs a `GroupKFold` split.
- [`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) selects earlier positional training partitions and later positional test partitions, assuming the input is chronologically ordered. Its `gap` is a **number of samples**, not elapsed time or a label-availability check. It ignores `groups`. Equal timestamps across a positional boundary, delayed labels, and as-of feature violations remain possible.

To audit either splitter, persist the stable row IDs corresponding to the returned train/test indices, supply the true per-fold `fit_at`, and join provenance from the same input snapshot. Export membership after any role filtering or training-time row selection. A splitter establishes its assignment rule, not which metadata or features the executed pipeline actually used.

## Reports and reproducibility

See [report format and verification](docs/report.md) for the JSON contract, witness ordering, and tests. See [benchmark results](docs/benchmark.md) for the local measured workload and reproduction command. Licensed under [MIT](LICENSE).
