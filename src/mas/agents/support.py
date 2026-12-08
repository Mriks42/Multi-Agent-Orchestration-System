"""Does the source a finding cites actually say it?

A finding with `source_ids` is "sourced", and everything downstream trusts that
word: the Writer states sourced findings flatly, `check_figures` treats their
figures as grounded, and the Reviewer and judge check the draft against them.
Nothing checked the citation itself. An approved Datadog report (2026-12-08)
stated "GAAP operating income was $230 million, a 24% operating margin". The
real figures are $9 million and 1%; $230 million is non-GAAP. The finding
cited an earnings-call transcript whose retrieved text did not say GAAP, and
every check downstream passed it, because every check trusts the finding.

So research now checks each finding against the text the model was shown for
the sources it cites -- title, snippet and the page excerpt it read:

* a figure absent from the cited sources but present in another source is a
  wrong index, and the finding is re-cited to the source that states it;
* a figure absent from every source is not sourced, whatever the citation
  says, and the finding is marked unsourced so the Writer has to hedge it;
* a GAAP label the cited sources never use gets a note saying so. Earnings
  calls say "non-GAAP" once and then quote figures bare, which is how a
  non-GAAP margin becomes a GAAP one in a finding;
* a profit figure with no basis at all gets the same note when the cited
  sentence gives none either. The next Datadog run stated "operating income
  was $230 million" bare, from the transcript sentence "Our Q4 operating income
  was $230 million" -- not wrong, but read as GAAP by anyone who assumes so.

Figures are matched with `figures.py`, so a finding that shows its arithmetic
on cited figures still counts as supported. What this cannot see is a claim
with no figure in it: a wrong name or a wrong direction still passes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..state import Finding, Source
from .figures import extract_figures, ungrounded_figures

# "GAAP" asserted as the basis -- not the "GAAP" inside "non-GAAP", nor the
# one in "GAAP or non-GAAP", which says the basis is unknown, not that it is GAAP.
_GAAP = re.compile(r"(?<![-\w])(?<!non )GAAP\b(?!\s*(?:/|or)\s*non)", re.IGNORECASE)

# Figures quoted bare on either basis, and any word that says which one. Not
# net income: unlabelled, it is GAAP by convention, the non-GAAP one being
# "adjusted" -- an Airbnb run had "net income was reduced by $90 million of
# tax matters" marked for nothing.
_PROFIT = re.compile(r"\b(?:gross (?:profit|margin)|operating (?:income|loss|margin)|"
                     r"EPS|earnings per share)\b", re.IGNORECASE)
_BASIS = re.compile(r"\bGAAP\b|\badjusted\b|basis not stated", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")

BASIS_NOTE = " (The cited source does not say whether this figure is GAAP or non-GAAP.)"


@dataclass
class Support:
    """What the check changed, for the trace and the evals."""

    recited: int = 0
    unsourced: int = 0
    basis_unstated: int = 0

    def note(self) -> str:
        parts = []
        if self.unsourced:
            parts.append(f"{self.unsourced} finding(s) cited sources that do not state them, now unsourced")
        if self.recited:
            parts.append(f"{self.recited} re-cited to the source that states them")
        if self.basis_unstated:
            parts.append(f"{self.basis_unstated} profit figure(s) whose source does not say GAAP or non-GAAP")
        return "; ".join(parts)


def _as_shown(source: Source) -> Source:
    """The source as research saw it: the page excerpt counts, not only the snippet."""
    return Source(title=source.title, url=source.url,
                  snippet=f"{source.snippet} {getattr(source, 'content', '') or ''}")


def _basis_beside(claim: str, text: str) -> bool:
    """Whether a cited sentence carrying one of the claim's figures names a basis."""
    figures = extract_figures(claim)
    for sentence in _SENTENCES.split(text):
        if _BASIS.search(sentence) and any(
                f.matches(g) for f in figures for g in extract_figures(sentence)):
            return True
    return False


def check_support(findings: list[Finding], sources: list[Source]) -> tuple[list[Finding], Support]:
    """Re-cite, unsource or annotate findings their citations do not support."""
    shown = [_as_shown(s) for s in sources]
    stated = [extract_figures(s.snippet + " " + s.title) for s in shown]
    support = Support()
    checked: list[Finding] = []

    for finding in findings:
        if not finding.source_ids:
            checked.append(finding)
            continue
        ids = list(finding.source_ids)
        missing = ungrounded_figures(finding.claim, [], [shown[i] for i in ids])
        if missing:
            elsewhere = {i for fig in missing for i, figs in enumerate(stated)
                         if i not in ids and any(fig.matches(g) for g in figs)}
            if not ungrounded_figures(finding.claim, [], [shown[i] for i in sorted(set(ids) | elsewhere)]):
                ids = sorted(set(ids) | elsewhere)
                support.recited += 1
            else:
                finding = finding.model_copy(update={"source_ids": [], "confidence": "low"})
                support.unsourced += 1
                checked.append(finding)
                continue

        cited_text = " ".join(shown[i].snippet + " " + shown[i].title for i in ids)
        if _GAAP.search(finding.claim) and not _GAAP.search(cited_text):
            finding = finding.model_copy(update={"claim": finding.claim + BASIS_NOTE})
            support.basis_unstated += 1
        elif (_PROFIT.search(finding.claim) and not _BASIS.search(finding.claim)
              and not _basis_beside(finding.claim, cited_text)):
            finding = finding.model_copy(update={"claim": finding.claim + BASIS_NOTE})
            support.basis_unstated += 1
        checked.append(finding.model_copy(update={"source_ids": ids}))
    return checked, support
