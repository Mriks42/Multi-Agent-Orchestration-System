"""Metrics computed from a finished run.

Deliberately deterministic: every metric here is a function of the final state,
with no model in the loop. An LLM judge would be the obvious alternative, but a
judge that drifts between runs cannot tell you whether a prompt change helped --
which is the entire reason to have evals. The trade-off is that these measure
form and provenance rather than prose quality; `reviewer_catch_rate` in
`seeded.py` covers the one judgement that matters most.

Every metric returns a float in [0, 1] where higher is better, except the
`*_count` fields which are raw counts and lower is better.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..agents.figures import Figure, audit_figures, extract_figures

# A figure stated as established fact: "revenue was $3 billion", "rose 20%".
# Attribution verbs ("reportedly", "estimated at") must NOT precede it.
_FIGURE = re.compile(
    r"\b(?:was|were|is|are|reached|totall?ed|hit|rose to|grew to|stands? at|"
    r"posted|reported(?! ly))\s+"
    r"(?:\$|€|£)?\d[\d,.]*\s*(?:%|percent|billion|million|trillion|bn|m\b)?",
    re.IGNORECASE,
)

_ATTRIBUTED = re.compile(
    r"\b(reportedly|estimated|approximately|around|roughly|about|"
    r"recollection|unverified|unconfirmed|allegedly|said to be)\b",
    re.IGNORECASE,
)

_CITATION = re.compile(r"\[(\d+)\]")
_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)


@dataclass
class Metrics:
    """One run's scores. Serialised straight to JSON for the eval report."""

    company: str = ""
    quarter: str = ""

    # Provenance -- the project's central concern
    sourced_finding_rate: float = 0.0
    orphan_citation_count: int = 0
    unattributed_figure_count: int = 0
    ungrounded_figure_count: int = 0
    """Material figures in the final report that no finding or source contains,
    and that are not shown as arithmetic on figures that do. Results made
    before 2026-12-07 (`figure_check` 1) counted shown calculations as well.

    The one measure here that no model touches: `check_figures` run on the
    published draft. Open issues depend on which Reviewer raised them, so
    swapping the reviewing model swaps the ruler; this count does not move
    with it, which is what makes a cross-provider comparison mean something.
    Like the Reviewer it checks against the findings, not reality -- see
    `agents/figures.py` for what it cannot see."""
    citations_unsupported: int = 0
    """Findings research cited but whose sources did not state them, marked
    unsourced by `agents/support.py` (2026-12-08 on). Before the check, every
    one of them counted toward `sourced_finding_rate`."""
    derived_figure_count: int = 0
    """Figures accepted only because the report shows them as a calculation.
    Neither good nor bad on its own; a jump means the check is accepting
    more, which is worth reading before believing a fall in ungrounded."""
    provenance_footer: bool = False
    revenue_correct: bool | None = None
    """Whether the report states the period's actual revenue, from the filing.
    None when the case has no ground truth. The only measure here checked
    against reality rather than against the report's own findings.

    It asks whether the right figure appears, not whether it is labelled as
    revenue: a correct number quoted in the wrong context would still count.
    A first, honest approximation -- not a parser of meaning."""

    searches_empty: int = 0
    pages_read: int = 0
    follow_up_searched: bool = False
    coverage_gap_count: int = 0
    """What research could not establish that the report needed -- today, the
    period's revenue for a company that publishes it."""

    # Grounding
    citation_count: int = 0
    cited_section_rate: float = 0.0
    distinct_sources_cited: int = 0

    # Process
    approved: bool = False
    revisions_used: int = 0
    open_issue_count: int = 0
    blocker_count: int = 0

    # Shape
    section_count: int = 0
    word_count: int = 0

    # Cost
    duration_s: float = 0.0
    error: str = ""

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _body(draft: str) -> str:
    """The report without its generated footers.

    Everything from the Provenance heading onward is apparatus: the provenance
    counts, and the review verdict stamped on at publication. Neither is prose
    the Writer produced, and the review block quotes the Reviewer verbatim --
    so an issue mentioning "[1]" would read as a citation to any metric scanning
    the raw draft. Every metric therefore measures this, not `draft`.
    """
    return draft.split("\n---\n\n## Provenance")[0]


def sourced_finding_rate(findings) -> float:
    """Share of findings backed by a retrieved source. The headline metric."""
    if not findings:
        return 0.0
    return sum(1 for f in findings if f.source_ids) / len(findings)


def orphan_citations(draft: str, sources) -> int:
    """Citations pointing past the end of the source list. Should always be 0."""
    return sum(1 for m in _CITATION.finditer(draft) if int(m.group(1)) >= len(sources))


def unattributed_figures(draft: str) -> int:
    """Figures stated as established fact without an attribution hedge nearby.

    A heuristic, not a parser: it counts sentences containing a bare figure and
    no attribution word. Useful as a trend across runs rather than an absolute.
    """
    count = 0
    for sentence in re.split(r"(?<=[.!?])\s+", _body(draft)):
        if _FIGURE.search(sentence) and not _ATTRIBUTED.search(sentence):
            count += 1
    return count


def cited_section_rate(draft: str) -> float:
    """Share of sections carrying at least one citation."""
    body = _body(draft)
    blocks = re.split(_HEADING, body)[1:]  # [heading, text, heading, text, ...]
    sections = list(zip(blocks[::2], blocks[1::2]))
    if not sections:
        return 0.0
    return sum(1 for _, text in sections if _CITATION.search(text)) / len(sections)


def states_revenue(draft: str, revenue_usd: float) -> bool:
    """Does the report body state this revenue, to whatever precision it writes?

    "$953 million" matches $953,194K and "$2.8 billion" matches $2,778M: the
    tolerance comes from the precision the report chose, exactly as
    `check_figures` treats rounding.
    """
    truth = Figure(kind="quantity", value=revenue_usd, tolerance=0.0, text="")
    return any(f.matches(truth) for f in extract_figures(_body(draft)))


def score_run(state, duration_s: float = 0.0, error: str = "",
              revenue_usd: float | None = None) -> Metrics:
    """Reduce a finished ReportState to its metrics."""
    draft = state.get("draft", "") or ""
    findings = state.get("findings", []) or []
    sources = state.get("sources", []) or []
    review = state.get("review")
    body = _body(draft)

    cited = {int(m.group(1)) for m in _CITATION.finditer(body)}
    ungrounded, derived = audit_figures(draft, findings, sources)

    return Metrics(
        company=state.get("company", ""),
        quarter=state.get("quarter", ""),
        sourced_finding_rate=round(sourced_finding_rate(findings), 3),
        orphan_citation_count=orphan_citations(body, sources),
        unattributed_figure_count=unattributed_figures(draft),
        ungrounded_figure_count=len(ungrounded),
        derived_figure_count=len(derived),
        provenance_footer="## Provenance" in draft,
        coverage_gap_count=len(state.get("coverage_gaps") or []),
        revenue_correct=None if revenue_usd is None else states_revenue(draft, revenue_usd),
        searches_empty=(state.get("research_stats") or {}).get("searches_empty", 0),
        pages_read=(state.get("research_stats") or {}).get("pages_read", 0),
        citations_unsupported=(state.get("research_stats") or {}).get("findings_unsourced", 0),
        follow_up_searched=bool((state.get("research_stats") or {}).get("follow_up")),
        citation_count=len(_CITATION.findall(body)),
        cited_section_rate=round(cited_section_rate(draft), 3),
        distinct_sources_cited=len(cited),
        approved=bool(review and review.approved),
        revisions_used=state.get("revision", 0),
        open_issue_count=len(review.issues) if review and not review.approved else 0,
        blocker_count=len(review.blockers) if review else 0,
        section_count=len(_HEADING.findall(body)),
        word_count=len(body.split()),
        duration_s=round(duration_s, 1),
        error=error,
    )


def _rate(values) -> float | None:
    """Share of True among the values that exist; None when none were checked."""
    checked = [v for v in values if v is not None]
    return round(sum(checked) / len(checked), 3) if checked else None


def aggregate(runs: list[Metrics]) -> dict[str, Any]:
    """Summarise a suite. Failed runs are counted, never silently averaged away."""
    ok = [m for m in runs if not m.error]
    failed = [m for m in runs if m.error]

    def mean(attr: str) -> float:
        return round(sum(getattr(m, attr) for m in ok) / len(ok), 3) if ok else 0.0

    return {
        "runs": len(runs),
        "succeeded": len(ok),
        "failed": len(failed),
        "failures": [{"company": m.company, "error": m.error} for m in failed],
        "sourced_finding_rate": mean("sourced_finding_rate"),
        "cited_section_rate": mean("cited_section_rate"),
        "citation_count": mean("citation_count"),
        "unattributed_figure_count": mean("unattributed_figure_count"),
        "ungrounded_figure_count": mean("ungrounded_figure_count"),
        "derived_figure_count": mean("derived_figure_count"),
        "coverage_gap_count": mean("coverage_gap_count"),
        "revenue_correct_rate": _rate([m.revenue_correct for m in ok]),
        "revenue_checked": sum(1 for m in ok if m.revenue_correct is not None),
        "searches_empty": mean("searches_empty"),
        "pages_read": mean("pages_read"),
        "citations_unsupported": mean("citations_unsupported"),
        "orphan_citation_count": sum(m.orphan_citation_count for m in ok),
        "approval_rate": round(sum(1 for m in ok if m.approved) / len(ok), 3) if ok else 0.0,
        "revisions_used": mean("revisions_used"),
        "word_count": mean("word_count"),
        "duration_s": mean("duration_s"),
    }
