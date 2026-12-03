"""Command-line entry point and non-clobbering report publication."""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

from . import __version__
from .audit import GROUP_POLICIES, audit
from .manifest import ContractError, load_manifest
from .report import render_html, render_json


def _limit(text: str) -> int:
    if re.fullmatch(r"[0-9]{1,5}", text):
        number = int(text)
        if number <= 10_000:
            return number
    raise argparse.ArgumentTypeError("must be an integer from 0 through 10000")


def _write_new(path: Path, text: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".foldledger-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
            output.write(text)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="foldledger", description="Audit an explicit temporal split manifest.", allow_abbrev=False
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    command = parser.add_subparsers(dest="command", required=True)
    audit_command = command.add_parser("audit", help="check fixed-fit train/test folds", allow_abbrev=False)
    audit_command.add_argument("--rows", type=Path, required=True, help="row metadata CSV")
    audit_command.add_argument("--folds", type=Path, required=True, help="fold fit-time CSV")
    audit_command.add_argument("--memberships", type=Path, required=True, help="train/test membership CSV")
    audit_command.add_argument("--group-policy", choices=GROUP_POLICIES, default="forbid", help="default: forbid")
    audit_command.add_argument("--witness-limit", type=_limit, default=10, help="per fold and check; default: 10")
    audit_command.add_argument("--json", type=Path, help="write to a new file instead of stdout")
    audit_command.add_argument("--html", type=Path, help="also write standalone HTML to a new file")
    args = parser.parse_args(argv)

    try:
        destinations = [path for path in (args.json, args.html) if path is not None]
        if len(set(path.resolve() for path in destinations)) != len(destinations):
            raise ContractError("--json and --html must name different files")
        for path in destinations:
            if path.exists() or path.is_symlink():
                raise ContractError(f"output already exists: {str(path)!r}")
            if not path.parent.is_dir():
                raise ContractError(f"output directory does not exist: {str(path.parent)!r}")
        report = audit(*load_manifest(args.rows, args.folds, args.memberships), args.group_policy, args.witness_limit)
        json_text = render_json(report)
        if args.html is not None:
            _write_new(args.html, render_html(report))
        if args.json is not None:
            _write_new(args.json, json_text)
        else:
            sys.stdout.buffer.write(json_text.encode("ascii"))
            sys.stdout.buffer.flush()
    except BrokenPipeError:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 2
    except (ContractError, OSError, RuntimeError) as exc:
        print(f"foldledger: {exc}", file=sys.stderr)
        return 2
    return 1 if report["status"] == "fail" else 0
