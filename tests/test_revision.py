"""The revision loop reaches the sections that need it, and only those.

Three defects lived here, all found by reading a live run rather than the code:
mechanical issues named no section, so one invented figure sent every section
back; an issue whose section the Reviewer paraphrased reached no section at
all, so a whole review was spent on an identical draft; and the revise prompt
lacked the provenance rules the draft prompt had.
"""

from __future__ import annotations

from conftest import FakeChatModel, make_deps

from mas.agents.figures import check_figures
from mas.agents.reviewer import check_citations, resolve_section
from mas.graph import route_after_review, run_report
from mas.state import Finding, Issue, Outline, Review, Section, Source

DRAFT = """# Acme — Q1 2025 $5 trillion ambitions

## Financial Performance

Revenue was $2.1 billion [0], up 31% on the year.

## Risks

Churn reached 31% in one segment [9].

---

## Provenance

1 of 1 findings are backed by a retrieved source.
"""

FINDINGS = [Finding(claim="Revenue was $2.1 billion.", topic="financials", source_ids=[0])]
SOURCES = [Source(title="Q1 release", snippet="revenue $2.1B")]
HEADINGS = ["Executive Summary", "Financial Performance", "Outlook and Recommendations"]


# ----------------------------------------------------- mechanical issues say where


def test_an_ungrounded_figure_is_raised_against_each_section_that_carries_it():
    issues = check_figures(DRAFT, FINDINGS, SOURCES)
    by_section = {(i.section, i.problem.split('"')[1]) for i in issues}
    assert by_section == {
        ("", "$5 trillion"),                 # only in the title: no one section owns it
        ("Financial Performance", "31%"),
        ("Risks", "31%"),                     # repeated: each copy needs fixing
    }
    assert all(i.severity == "major" for i in issues)


def test_the_generated_footer_is_never_a_section():
    assert all(i.section != "Provenance" for i in check_figures(DRAFT, FINDINGS, SOURCES))


def test_an_orphan_citation_is_raised_against_its_section():
    issues = check_citations(DRAFT, SOURCES)
    assert [(i.section, i.severity) for i in issues] == [("Risks", "blocker")]
    assert "[9]" in issues[0].problem


# ----------------------------------------------------- the Reviewer's names, resolved


def test_a_section_name_resolves_to_the_heading_it_means():
    assert resolve_section("Financial Performance", HEADINGS) == "Financial Performance"
    assert resolve_section("financial performance", HEADINGS) == "Financial Performance"
    assert resolve_section("Executive Summary:", HEADINGS) == "Executive Summary"
    assert resolve_section("Financial performance analysis", HEADINGS) == "Financial Performance"
    assert resolve_section("Recommendations", HEADINGS) == "Outlook and Recommendations"
    assert resolve_section("Finacial Performance", HEADINGS) == "Financial Performance"


def test_a_name_matching_nothing_becomes_report_wide_rather_than_vanishing():
    assert resolve_section("Competitive Landscape", HEADINGS) == ""
    assert resolve_section("", HEADINGS) == ""


# ----------------------------------------------------- routing


def test_an_unapproved_review_with_nothing_to_fix_publishes():
    """A revision pass would dispatch no section and re-review the same draft."""
    state = {"review": Review(approved=False, issues=[]), "revision": 1, "max_revisions": 3}
    assert route_after_review(state) == "publish"


def test_an_unapproved_review_with_issues_still_revises():
    issue = Issue(severity="major", section="Risks", problem="p", fix="f")
    state = {"review": Review(approved=False, issues=[issue]), "revision": 1, "max_revisions": 3}
    assert route_after_review(state) == "revise"


# ----------------------------------------------------- end to end through the graph


OUTLINE = Outline(title="Acme — Q1 2025", sections=[
    Section(heading="Financial Performance", purpose="p"),
    Section(heading="Risks", purpose="p"),
])


# The fake search returns no sources, so the stub prose cites nothing: a "[0]"
# here would be an orphan citation, and `check_citations` would rightly send
# that section back too.
def _writer(text_handler):
    return FakeChatModel(
        handlers={
            "_Queries": lambda s, m, mm: s(queries=["q"]),
            "_Findings": lambda s, m, mm: s(findings=FINDINGS),
            "Outline": lambda s, m, mm: OUTLINE,
        },
        text_handler=text_handler,
    )


def _revised(writer) -> list[str]:
    """The headings each revision call was for, read off the prompts sent."""
    out = []
    for kind, messages in writer.calls:
        user = messages[-1]["content"]
        if kind == "text" and user.startswith("You are revising"):
            out.append(user.split("Section: ", 1)[1].split("\n", 1)[0])
    return out


def test_an_invented_figure_revises_only_the_section_that_has_it():
    def text(messages, model):
        user = messages[-1]["content"]
        if user.startswith("You are revising"):
            return "Losses are not disclosed."
        if "Section to write: Risks" in user:
            return "Losses could reach $9.9 billion."
        return "Revenue was $2.1 billion."

    writer = _writer(text)
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(approved=False)})
    state = run_report(make_deps(writer, reviewer), "Acme", "Q1 2025", max_revisions=3)

    assert _revised(writer) == ["Risks"], "the figure was in Risks, so only Risks is rewritten"
    assert "$9.9 billion" not in state["draft"]
    reviews = sum(1 for kind, _ in reviewer.calls if kind == "Review")
    assert reviews == 2, "the clean second draft has nothing to fix, so it publishes"


def test_a_paraphrased_section_name_still_reaches_its_section():
    """Before: '0 of 2 section(s) revised', and gpt-4o re-reviewed an identical draft."""
    writer = _writer(lambda messages, model: "Revenue was $2.1 billion.")
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(
        approved=False,
        issues=[Issue(severity="major", section="Risk factors", problem="thin", fix="expand")],
    )})
    state = run_report(make_deps(writer, reviewer), "Acme", "Q1 2025", max_revisions=2)

    assert _revised(writer) == ["Risks"]
    assert "writer: pass 2, 1 of 2 section(s) revised" in state["trace"]
    assert state["review"].issues[0].section == "Risks", "the published verdict names the real heading"


def test_the_revise_prompt_carries_the_provenance_and_period_rules():
    writer = _writer(lambda messages, model: "Revenue was $2.1 billion.")
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(
        approved=False,
        issues=[Issue(severity="major", section="Risks", problem="thin", fix="expand")],
    )})
    run_report(make_deps(writer, reviewer), "Acme", "Q1 2025", max_revisions=2)

    revise = next(m[-1]["content"] for k, m in writer.calls
                  if k == "text" and m[-1]["content"].startswith("You are revising"))
    assert "A finding marked UNSOURCED is the model's recollection" in revise
    assert "PERIOD DISCIPLINE — the requested period is Q1 2025" in revise
