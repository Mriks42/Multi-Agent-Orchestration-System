"""Reviewer Agent: fact-checks the draft and decides whether it ships.

It gets the findings, and the text of the sources behind them, as the evidence;
the draft is the thing under test. Its verdict drives the one cycle in the graph:
not approved sends the draft back to the Writer with actionable fixes attached.

A claim counts as supported when a finding backs it or when the source it cites
states it. Findings alone were the bar until 2026-12-07, while the Writer was
shown the same sources and told to cite them, and `check_figures` counted their
text as evidence: two live runs spent major issues and blockers on details the
cited source plainly stated -- objections the Writer could only answer by
deleting a supported, cited fact. The evidence is still the research, never the
Reviewer's own knowledge.
"""

from __future__ import annotations

import difflib
import logging
import re

from ..deps import Deps
from ..state import Issue, ReportState, Review
from .base import ask, format_findings, format_sources, report_body, split_sections
from .figures import check_figures, extract_figures

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a fact-checker and editor. You are adversarial about evidence: a "
    "statement is unsupported unless a finding backs it or the source it cites "
    "states it. You are specific about fixes so the writer can act on them "
    "without guessing."
)

PROMPT = """Company: {company} | Period: {quarter}

Evidence — the findings the research agent gathered:
{findings}

The sources behind them, with the text retrieved from each:
{sources}

A statement is supported if a finding backs it, or if it cites a source [n]
whose text above states it. Nothing else counts as established fact -- not your
own knowledge, and not a source the statement does not cite.

Draft report under review:
---
{draft}
---

Review the draft and report back.
1. Flag every statement that neither a finding nor the text of the source it
   cites supports, especially invented figures, dates, percentages and named
   entities. List them in `unsupported_claims` and raise a matching issue.
1a. A finding marked UNSOURCED is model recollection, NOT established fact. If
   the draft states an unsourced figure flatly ("revenue was $3 billion")
   instead of attributing it ("reportedly around $3 billion"), that is a
   blocker. Check every number in the draft against this rule.
1b. A sentence that openly says information is unavailable or was not disclosed
   is honest reporting, NOT an unsupported claim. Never flag it as one. Raise a
   minor issue only if such hedging has grown long enough to pad the section.
1c. Check that every figure belongs to {quarter}. Sources often report adjacent
   quarters, trailing-twelve-month totals or full years. A figure from another
   period presented as this one's is a blocker, and conflicting values for the
   same metric usually mean a period mismatch rather than disagreeing sources.
2. Raise issues for structural problems too: a section that misses its purpose,
   contradictions between sections, or padding with no content.
3. Severity: "blocker" for a factual error or fabrication, "major" for a real
   gap in substance, "minor" for style. Set `section` to the exact heading when
   the issue belongs to one section.
4. Every issue needs a `fix` the writer can execute directly.
5. Set `approved` to true only if there are no blocker or major issues.

This is draft {revision} of at most {max_revisions}."""


_CITATION = re.compile(r"\[(\d+)\]")


def check_citations(draft: str, sources) -> list[Issue]:
    """Find citations pointing past the end of the source list.

    A deterministic check, because the model is unreliable at it: an eval probe
    planting `[47]` against two sources passed review untouched. Anything code
    can verify exactly should not be delegated to a model that verifies it
    sometimes -- the LLM judges meaning, arithmetic like this is checked here.

    Raised against the section holding the citation, for the same reason as
    `check_figures`: a section-less issue sends every section back.
    """
    issues = []
    for heading, text in split_sections(draft):
        orphans = sorted({int(m.group(1)) for m in _CITATION.finditer(text)
                          if int(m.group(1)) >= len(sources)})
        issues += [
            Issue(
                severity="blocker",
                section=heading,
                problem=f"Citation [{n}] refers to a source that does not exist "
                        f"(only {len(sources)} source(s) were retrieved).",
                fix=f"Remove [{n}] or replace it with a valid source index "
                    f"(0-{len(sources) - 1})." if sources else f"Remove [{n}]; no sources were retrieved.",
            )
            for n in orphans
        ]
    return issues


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


_FILLER = frozenset({"a", "an", "and", "the", "of", "for", "in", "on", "to", "section"})


def _words(text: str) -> frozenset[str]:
    """Content words, crudely singular: "Risks" and "risk factors" share "risk"."""
    return frozenset(
        w[:-1] if len(w) > 3 and w.endswith("s") else w
        for w in _normalise(text).split() if w not in _FILLER
    )


def resolve_section(name: str, headings: list[str]) -> str:
    """The outline heading an issue's `section` means, or "" if none.

    The Writer routes an issue to a section by exact heading, and the Reviewer
    is a model: it writes "Financial performance analysis" for a section
    headed "Financial Performance". An unmatched issue reached no section at
    all, so the revision pass rewrote nothing and the most expensive call in
    the pipeline re-reviewed an identical draft.

    Matched in order of confidence: exact, then ignoring case and punctuation,
    then one name's content words containing the other's ("Risk factors" for
    "Risks"), then close spelling. Word matching counts only when exactly one
    heading qualifies -- two candidates is a guess. An issue that still matches
    nothing becomes report-wide. That over-revises, but it never
    strands the issue -- and a stranded issue costs a whole review for nothing.
    """
    if not name.strip():
        return ""
    if name in headings:
        return name

    by_norm = {_normalise(h): h for h in headings}
    wanted = _normalise(name)
    if wanted in by_norm:
        return by_norm[wanted]

    words = _words(name)
    overlapping = [
        h for h in headings
        if words and _words(h) and (_words(h) <= words or words <= _words(h))
    ]
    if len(overlapping) == 1:
        return overlapping[0]

    close = difflib.get_close_matches(wanted, list(by_norm), n=1, cutoff=0.75)
    if close:
        return by_norm[close[0]]

    log.warning("reviewer: issue section %r matches no heading; treating it as report-wide", name)
    return ""


def _financial_section(outline) -> str:
    """Where a missing revenue figure belongs: the financial section if there is
    one, else the summary, else the first section -- never report-wide, which
    would send every section back to add one number."""
    if outline is None or not outline.sections:
        return ""
    for section in outline.sections:
        if re.search(r"financ|revenue|results|performance", section.heading, re.I):
            return section.heading
    for section in outline.sections:
        if section.is_synthesising:
            return section.heading
    return outline.sections[0].heading


def check_period_revenue(draft: str, findings, index: int | None, quarter: str,
                         section: str = "") -> list[Issue]:
    """Raise it when research found the period's revenue and the draft omits it.

    The writer can fix this one -- the figure is in the findings -- so it is an
    issue. When research found no figure at all, no revision can supply it, and
    raising an issue would only spend the revision budget on an objection
    nothing can satisfy; that case is a coverage gap instead, which blocks
    approval without asking the writer for the impossible.
    """
    if index is None or not 0 <= index < len(findings):
        return []
    finding = findings[index]
    wanted = [f for f in extract_figures(finding.claim) if f.kind == "quantity"]
    stated = extract_figures(report_body(draft))
    if not wanted or any(w.matches(s) for w in wanted for s in stated):
        return []
    cite = "".join(f"[{i}]" for i in finding.source_ids)
    return [Issue(
        severity="major",
        section=section,
        problem=f"The report never states the {quarter} revenue, which the findings give: "
                f"\"{finding.claim}\" A quarterly report that omits it has not answered "
                f"the first question a reader asks.",
        fix=f"State the {quarter} revenue from that finding, citing {cite}.",
    )]


def make_reviewer_node(deps: Deps):
    """Build the graph node that reviews the draft."""

    def review(state: ReportState) -> dict:
        # The generated footers are stripped first. They are computed from the
        # state, so reviewing them produces objections the Writer cannot act on
        # -- see `report_body`.
        draft = report_body(state.get("draft", ""))

        verdict = ask(
            deps.reviewer_llm,
            Review,
            SYSTEM,
            PROMPT.format(
                company=state["company"],
                quarter=state["quarter"],
                findings=format_findings(state.get("findings", [])),
                sources=format_sources(state.get("sources", [])),
                draft=draft,
                revision=state.get("revision", 1),
                max_revisions=state.get("max_revisions", 2),
            ),
            meter=deps.meter("Reviewer Agent"),
        )

        # Mechanical checks the model is unreliable at, merged into its verdict.
        orphans = check_citations(draft, state.get("sources", []))
        if orphans:
            verdict.issues = list(verdict.issues) + orphans
            log.info("reviewer: %d orphan citation(s) caught mechanically", len(orphans))

        ungrounded = check_figures(draft, state.get("findings", []), state.get("sources", []))
        if ungrounded:
            verdict.issues = list(verdict.issues) + ungrounded
            log.info("reviewer: %d ungrounded figure(s) caught mechanically", len(ungrounded))

        outline = state.get("outline")
        missing = check_period_revenue(
            draft, state.get("findings", []), state.get("revenue_finding"),
            state["quarter"], _financial_section(outline),
        )
        if missing:
            verdict.issues = list(verdict.issues) + missing
            log.info("reviewer: the period's revenue is in the findings but not the draft")

        # Pin every issue to a real heading, so the revision reaches it.
        if outline is not None:
            headings = [section.heading for section in outline.sections]
            for issue in verdict.issues:
                issue.section = resolve_section(issue.section, headings)

        # The model is asked to be consistent here, but the graph's exit
        # condition depends on it, so enforce it rather than trusting it.
        if verdict.approved and any(
            i.severity in ("blocker", "major") for i in verdict.issues
        ):
            verdict.approved = False

        # A coverage gap is not something the writer can fix, so it adds no
        # issue -- but an incomplete report is not an approved one.
        if verdict.approved and state.get("coverage_gaps"):
            verdict.approved = False
            log.info("reviewer: approval withheld for coverage gaps")

        log.info(
            "reviewer: approved=%s, %d issues, %d unsupported claims",
            verdict.approved, len(verdict.issues), len(verdict.unsupported_claims),
        )
        return {
            "review": verdict,
            "trace": [
                f"reviewer: {'approved' if verdict.approved else 'changes requested'} "
                f"({len(verdict.issues)} issue(s), {len(verdict.unsupported_claims)} unsupported)"
            ],
        }

    return review
