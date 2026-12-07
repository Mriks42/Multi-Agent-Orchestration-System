"""Plant wrong figures in stored reports and see what the figure check lets through.

`check_figures` accepts a figure missing from the evidence when the report
shows it as arithmetic on figures that are there. That buys back the correct
calculations it used to flag -- and opens a door: a wrong number can be let
through if some sum or ratio of its neighbours happens to equal it. The
probe suite cannot measure that; it plants four defects. This plants
hundreds, in real reports, offline and free.

For every distinct figure in every stored report, its first occurrence is
scaled by each factor and written back in the same format, and the check is
run again on the altered report. A wrong figure the check does not flag is a
false acceptance. Figures are taken in two groups, because the risk differs:

- **grounded** -- a figure from the evidence, as if the writer misquoted it.
- **derived** -- a calculation's result, as if the writer got the arithmetic
  wrong. These sit beside calculation words and operands, the conditions the
  check accepts on, so this is where false acceptances concentrate.

A planted value that happens to exist in the evidence is skipped: that is
grounding, which was never this change's business. Needs a result stored with
its evidence (`mas-eval` from 2026-12-07 on).
"""

from __future__ import annotations

import re

from ..agents.base import report_body
from ..agents.figures import _CITATION, _FIGURE, _evidence_text, audit_figures, extract_figures
from ..state import Finding, Source

FACTORS = (0.75, 0.9, 1.1, 1.25)
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _scaled(text: str, factor: float) -> str:
    """The figure as written, its number scaled, in the same format."""
    m = _NUMBER.search(text)
    raw = m.group(0)
    decimals = len(raw.partition(".")[2])
    value = float(raw.replace(",", "")) * factor
    number = f"{value:,.{decimals}f}" if "," in raw else f"{value:.{decimals}f}"
    return text[:m.start()] + number + text[m.end():]


def _spans(body: str):
    """Each figure in the body with its exact position.

    Citations are blanked to equal length, not removed, so positions in the
    scanned text are positions in the body.
    """
    blanked = _CITATION.sub(lambda m: " " * len(m.group()), body)
    for m in _FIGURE.finditer(blanked):
        text = m.group(0).strip()
        figures = extract_figures(text)
        if figures:
            yield m.start() + len(m.group(0)) - len(m.group(0).lstrip()), figures[0]


def plant_figures(run: dict, factors=FACTORS) -> dict:
    """Plant wrong figures in every stored report; count what the check catches."""
    drafts, stored = run.get("drafts") or {}, run.get("evidence") or {}
    tally = {group: {"planted": 0, "caught": 0, "accepted": 0} for group in ("grounded", "derived")}
    flagged = derived_total = reports = 0
    accepted: list[dict] = []

    for label, draft in drafts.items():
        if label not in stored:
            continue
        reports += 1
        findings = [Finding(**f) for f in stored[label].get("findings", [])]
        sources = [Source(**s) for s in stored[label].get("sources", [])]
        evidence = extract_figures(_evidence_text(findings, sources))
        ungrounded, derived = audit_figures(draft, findings, sources)
        flagged += len(ungrounded)
        derived_total += len(derived)

        body, seen = report_body(draft), set()
        for pos, figure in _spans(body):
            if figure.text in seen:
                continue
            seen.add(figure.text)
            if any(figure.matches(e) for e in evidence):
                group = "grounded"
            elif any(figure.matches(d) for d in derived):
                group = "derived"
            else:
                continue  # already flagged: nothing to plant over

            for factor in factors:
                wrong_text = _scaled(figure.text, factor)
                wrong = extract_figures(wrong_text)[0]
                if wrong.matches(figure) or any(wrong.matches(e) for e in evidence):
                    continue
                altered = body[:pos] + wrong_text + body[pos + len(figure.text):]
                still, _ = audit_figures(altered, findings, sources)
                tally[group]["planted"] += 1
                if any(wrong.matches(u) for u in still):
                    tally[group]["caught"] += 1
                else:
                    tally[group]["accepted"] += 1
                    accepted.append({"report": label, "was": figure.text, "planted": wrong_text})

    return {
        "reports": reports,
        "flagged": flagged,
        "derived": derived_total,
        "planted": tally,
        "accepted": accepted,
    }
