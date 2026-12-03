"""Render audit reports. HTML is escaped and has no external dependencies."""

import json
from html import escape

from .audit import RULES, Report


def render_json(report: Report) -> str:
    return json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n"


_STYLE = """
:root { color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif; }
body { max-width: 72rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
header { border-bottom: 1px solid GrayText; padding-bottom: 1rem; }
h1 { margin: .25rem 0; font-size: clamp(2rem, 5vw, 3.5rem); line-height: 1.1; }
h2, code, td { overflow-wrap: anywhere; }
.brand { font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
.status { display: inline-block; border: 2px solid currentColor; border-radius: .4rem; padding: .2rem .6rem; }
.metrics { display: flex; flex-wrap: wrap; gap: .75rem; }
.metrics div { padding: .65rem 1rem; border: 1px solid GrayText; border-radius: .4rem; }
dd { margin: 0; font-size: 1.4rem; font-weight: 700; }
section { margin: 2rem 0; }
details { padding: .6rem .25rem; border-top: 1px solid GrayText; }
summary { cursor: pointer; }
.table { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
td, th { text-align: left; vertical-align: top; border-bottom: 1px solid GrayText; padding: .45rem; }
caption { text-align: left; font-weight: 600; }
footer { border-top: 1px solid GrayText; padding-top: 1rem; }
@media print { body { padding: 0; } }
"""
_STATUS = {"fail": "Failed", "pass": "Passed", "pass_with_warnings": "Passed with warnings"}


def _witness_table(code: str, witnesses: list[dict]) -> str:
    if not witnesses:
        return ""
    if code == "group_overlap":
        headers = ("Group", "Example training row", "Example test row", "Training rows", "Test rows")
        rows = [
            [item[key] for key in ("group_id", "train_row_id", "test_row_id", "train_rows", "test_rows")]
            for item in witnesses
        ]
    else:
        headers = ("Row", "Observed field", "Observed time", "Cutoff field", "Cutoff time")
        rows = [
            [item[key] if item[key] is not None else "Unknown" for key in (
                "row_id", "observed_field", "observed_at", "cutoff_field", "cutoff_at"
            )]
            for item in witnesses
        ]
    headings = "".join(f'<th scope="col">{heading}</th>' for heading in headers)
    body = "".join(
        "<tr>" + "".join(f"<td><code>{escape(str(value))}</code></td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        '<div class="table"><table><caption>Row-level witnesses</caption>'
        f"<thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def render_html(report: Report) -> str:
    status = _STATUS[report["status"]]
    metrics = "".join(
        f"<div><dt>{name.replace('_', ' ').capitalize()}</dt><dd>{count:,}</dd></div>"
        for name, count in report["summary"].items()
    )
    parts = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FoldLedger | Temporal split audit</title><style>{_STYLE}</style></head>
<body><header><div class="brand">FoldLedger · report v{report['schema_version']}</div>
<h1>Temporal split audit</h1><strong class="status">{status}</strong>
<p>Group policy: <code>{escape(report['group_policy'])}</code> ·
Witness limit per check per fold: {report['witness_limit']:,}</p></header>
<main><dl class="metrics">{metrics}</dl>
<p>Errors and warnings count row findings or overlapping groups, not unique rows.
All times are UTC. Unassigned rows are validated but not audited.</p>"""]
    if len(report["folds"]) > 1:
        links = "".join(
            f'<li><a href="#fold-{index}">{escape(fold["fold_id"])}</a></li>'
            for index, fold in enumerate(report["folds"], 1)
        )
        parts.append(f'<nav aria-label="Fold index"><ul>{links}</ul></nav>')
    for index, fold in enumerate(report["folds"], 1):
        parts.append(
            f'<section id="fold-{index}"><h2>Fold <code>{escape(fold["fold_id"])}</code></h2>'
            f'<p>Fit: <code>{fold["fit_at"]}</code> · {fold["train_rows"]:,} train · {fold["test_rows"]:,} test</p>'
        )
        for code, check in fold["checks"].items():
            count = check["count"]
            if count is None:
                badge = "Skipped"
            elif count == 0:
                badge = "No findings"
            else:
                unit = "group" if code == "group_overlap" else "row"
                plural = "" if count == 1 else "s"
                badge = f"{check['severity'].capitalize()} · {count:,} {unit}{plural}"
            parts.append(
                f'<details{" open" if count else ""}><summary><strong>{badge}</strong> · '
                f'<code>{code}</code></summary><p>{RULES[code]}</p>'
            )
            parts.append(_witness_table(code, check["witnesses"]))
            if check["omitted_witnesses"]:
                parts.append(f"<p>{check['omitted_witnesses']:,} witnesses omitted by the report limit.</p>")
            parts.append("</details>")
        parts.append("</section>")
    parts.append("""</main><footer>This audit checks the supplied membership and availability metadata only.
A pass does not validate feature lineage, estimator fitting, or real-world data availability.</footer>
</body></html>""")
    return "\n".join(parts) + "\n"
