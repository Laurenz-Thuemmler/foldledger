"""Strict, line-oriented CSV inputs for the fixed-fit model."""

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


class ContractError(ValueError):
    """A manifest cannot be interpreted without guessing."""


@dataclass(frozen=True, slots=True)
class Row:
    row_id: str
    group_id: str
    prediction_at: datetime
    features_available_at: datetime
    label_available_at: datetime | None


@dataclass(slots=True)
class Fold:
    fit_at: datetime
    train: list[Row] = field(default_factory=list)
    test: list[Row] = field(default_factory=list)


ROW_HEADER = ("row_id", "group_id", "prediction_at", "features_available_at", "label_available_at")
FOLD_HEADER = ("fold_id", "fit_at")
MEMBERSHIP_HEADER = ("fold_id", "role", "row_id")
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_CELL = r'(?:[^,\r\n"]*|"(?:[^"\r\n]|"")*")'
_RECORD = re.compile(rf"{_CELL}(?:,{_CELL})*")
_MAX_RECORD_CHARS = 8192


def utc_text(value: datetime) -> str:
    return value.isoformat(timespec="microseconds").removesuffix("+00:00") + "Z"


def _timestamp(value: str, where: str, name: str) -> datetime:
    if _TIMESTAMP.fullmatch(value) and not value.endswith("-00:00"):
        try:
            return datetime.fromisoformat(value).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ContractError(f"{where}: {name} must be a valid timestamp with an explicit UTC offset")


def _identifier(value: str, where: str, name: str) -> str:
    if not value or len(value) > 256 or value != value.strip() or not value.isprintable():
        raise ContractError(f"{where}: {name} must be 1–256 printable characters without edge whitespace")
    return value


def _records(path: Path, header: tuple[str, ...]) -> Iterator[tuple[str, list[str]]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            line_number = 0
            while raw := source.readline(_MAX_RECORD_CHARS + 3):
                line_number += 1
                where = f"{str(path)!r}:{line_number}"
                text = raw.removesuffix("\n")
                if raw.endswith("\r\n"):
                    text = text.removesuffix("\r")
                if len(text) > _MAX_RECORD_CHARS:
                    raise ContractError(f"{where}: CSV record exceeds {_MAX_RECORD_CHARS} characters")
                if not text or not _RECORD.fullmatch(text):
                    raise ContractError(f"{where}: malformed CSV record (multiline fields are not supported)")
                cells = next(csv.reader([text], strict=True))
                if line_number == 1:
                    if tuple(cells) != header:
                        raise ContractError(f"{where}: expected exact header {','.join(header)}")
                elif len(cells) != len(header):
                    raise ContractError(f"{where}: expected {len(header)} fields, got {len(cells)}")
                else:
                    yield where, cells
            if line_number == 0:
                raise ContractError(f"{str(path)!r}: missing CSV header")
    except (UnicodeError, csv.Error) as exc:
        raise ContractError(f"{str(path)!r}: invalid UTF-8 or CSV: {exc}") from exc


def load_manifest(rows_path: Path, folds_path: Path, memberships_path: Path) -> tuple[int, dict[str, Fold]]:
    rows: dict[str, Row] = {}
    for where, cells in _records(rows_path, ROW_HEADER):
        row_id, group_id, prediction, features, label = cells
        _identifier(row_id, where, "row_id")
        if row_id in rows:
            raise ContractError(f"{where}: duplicate row_id {row_id!r}")
        rows[row_id] = Row(
            row_id,
            _identifier(group_id, where, "group_id"),
            _timestamp(prediction, where, "prediction_at"),
            _timestamp(features, where, "features_available_at"),
            _timestamp(label, where, "label_available_at") if label else None,
        )

    folds: dict[str, Fold] = {}
    seen: dict[str, dict[str, str]] = {}
    for where, cells in _records(folds_path, FOLD_HEADER):
        fold_id, fit = cells
        _identifier(fold_id, where, "fold_id")
        if fold_id in folds:
            raise ContractError(f"{where}: duplicate fold_id {fold_id!r}")
        folds[fold_id] = Fold(_timestamp(fit, where, "fit_at"))
        seen[fold_id] = {}
    if not folds:
        raise ContractError(f"{str(folds_path)!r}: at least one fold is required")

    for where, cells in _records(memberships_path, MEMBERSHIP_HEADER):
        fold_id, role, row_id = cells
        if role not in ("train", "test"):
            raise ContractError(f"{where}: role must be 'train' or 'test'")
        if fold_id not in folds:
            raise ContractError(f"{where}: unknown fold_id {fold_id!r}")
        if row_id not in rows:
            raise ContractError(f"{where}: unknown row_id {row_id!r}")
        prior = seen[fold_id].get(row_id)
        if prior == role:
            raise ContractError(f"{where}: duplicate membership of row {row_id!r} in fold {fold_id!r}")
        if prior is not None:
            raise ContractError(f"{where}: row {row_id!r} is both train and test in fold {fold_id!r}")
        seen[fold_id][row_id] = role
        fold = folds[fold_id]
        (fold.train if role == "train" else fold.test).append(rows[row_id])

    for fold_id in sorted(folds):
        if not folds[fold_id].train or not folds[fold_id].test:
            raise ContractError(f"fold {fold_id!r}: both train and test must be nonempty")
    return len(rows), folds
