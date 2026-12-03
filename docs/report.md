# Report format and verification

## JSON schema version 1

Each completed audit returns one object with `schema_version`, `status`, `group_policy`, `witness_limit`, `summary`, and `folds`. Use `schema_version` when branching in a consumer.

- `status` is `pass`, `pass_with_warnings`, or `fail`. The latter takes precedence when both errors and warnings are present. Invalid input has no audit object.
- `summary`: `folds`, `input_rows`, `assigned_rows`, `unassigned_rows`, `memberships`, `errors`, `warnings`. Assigned rows count unique IDs; memberships count every role assignment. Errors and warnings sum the corresponding check counts across folds. One row may contribute to multiple checks and multiple folds; these are not unique-row totals.
- Each element of `folds`: `fold_id`, `fit_at`, `train_rows`, `test_rows`, `checks`. `checks` maps every check code in the README to a `severity`, `count`, `omitted_witnesses`, and `witnesses`. Severity is `error`, `warning`, or `skipped`. An evaluated check has an exact nonnegative count; a skipped check has a null count, zero omitted witnesses, and no witnesses.
- A time witness has `row_id`, `observed_field`, `observed_at`, `cutoff_field`, and `cutoff_at`. A null `observed_at` means unknown training-label availability. For training features the earlier cutoff is reported, with the row prediction chosen on ties. For test features the cutoff belongs to that test row, not another row or the fold fit.
- A group witness has `group_id`, `train_row_id`, `test_row_id`, `train_rows`, and `test_rows`. It names the lexically first row in each role for that group and the exact group size in each role. Counts are of groups, not pairs of rows.
- `--witness-limit` is 0–10,000, per fold **per check** (default 10). Time witnesses are first by row ID; group witnesses are first by group ID. The cap affects neither counts nor status. `omitted_witnesses` is the difference between the count and the number retained.

Fold IDs and witness IDs are ordered by Unicode code points. Timestamps render in UTC with six fractional digits and `Z`. JSON uses two-space indentation, ASCII escaping, LF line breaks, and a final LF. Semantically equivalent valid files (record order, CSV quoting, and offsets representing the same instants) produce identical bytes with the same settings. There are no file paths, machine settings, clocks, or input digests in the report; archive and hash the input artifacts separately if evidence identity matters. Identical reports need not mean identical inputs.

## Verification

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

The reference enumerates a finite event clock and checks which observations are visible as events occur, rather than using the production cutoff comparisons. It enumerates the Cartesian product of train/test rows for group matches; production instead counts groups directly and never materializes row pairs. Exhaustive coverage is **5,832 two-row cases** over three instants, train label missingness, overlap/no overlap, and all group policies. Another **250 seeded three-fold datasets** are checked at three witness limits and three policies (6,750 fold-policy-limit comparisons), including permutations and aggregate checks. Neither experiment is an exhaustive proof for arbitrary input sizes or an independent review of the chosen model.

Integration tests check malformed input, foreign keys, duplicate assignments, timestamp normalization and precision, output/exit behavior, HTML escaping, and the worked example. CI builds distribution artifacts before installing the wheel and runs the same tests on a Python/OS matrix.

## Scaling model

The parser stores row metadata and explicit memberships in memory and validates keys with dictionaries. The engine sorts each fold's role lists by row ID and scans them once for temporal findings. Group processing uses hash counts plus bounded ordered selection of group witnesses, not a pairwise join. For `R` input rows, `M` memberships, and `F` folds, the expected runtime before rendering is bounded by `O(R + M log(M+1) + F log(F+1))` (bounded record lengths and average hash-table behavior). Memory is `O(R + M + F + W)` for `W` retained witnesses, plus report serialization bytes. This is an in-memory audit, not a streaming or external-memory system.
