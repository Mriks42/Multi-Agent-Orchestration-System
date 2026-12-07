"""A quarterly report must state the quarter's revenue, or say plainly that it could not.

The first approved report in the project's history contained no Q1 revenue:
search failed on three of five queries, the earnings release never reached the
evidence, and the Reviewer -- which checks consistency with the findings, not
completeness against the request -- found nothing false and approved. These
tests pin the three layers added in response: failed searches are visible,
research looks again for the release, and an incomplete report is never
approved.
"""

from __future__ import annotations

from conftest import FakeChatModel, make_deps

from mas.agents.research import (
    follow_up_queries,
    make_research_node,
    period_revenue_finding,
    spelled_period,
)
from mas.agents.reviewer import _financial_section, check_period_revenue
from mas.graph import run_report
from mas.state import Finding, Outline, Review, Section, Source

RELEASE = Source(title="Datadog Announces First Quarter 2025 Financial Results",
                 url="https://ir.example/q1", snippet="Revenue was $762 million, up 25%.")
MARKET = Source(title="Observability market report", url="https://m.example", snippet="market")
REVENUE = Finding(claim="Datadog's Q1 2025 revenue was $761.6 million, up 25%.",
                  topic="financials", source_ids=[0])


# ------------------------------------------------------------------ helpers


def test_a_period_is_spelled_the_way_releases_title_it():
    assert spelled_period("Q1 2025") == "first quarter 2025"
    assert spelled_period("Q3 FY2026") == "third quarter fiscal 2026"
    assert spelled_period("H1 2025") == "first half 2025"
    assert spelled_period("FY2024") == "fiscal 2024"


def test_follow_up_queries_aim_at_the_release_itself():
    assert "Datadog announces first quarter 2025 financial results" in follow_up_queries("Datadog", "Q1 2025")


def test_only_a_sourced_amount_counts_as_the_periods_revenue():
    unsourced = Finding(claim="Revenue was reportedly $761.6 million.", topic="f")
    no_amount = Finding(claim="Datadog reported Q1 results in May.", topic="f", source_ids=[0])
    findings = [REVENUE, unsourced, no_amount]
    assert period_revenue_finding(findings, 0) == 0
    assert period_revenue_finding(findings, 1) is None, "recollection does not answer the question"
    assert period_revenue_finding(findings, 2) is None
    assert period_revenue_finding(findings, 7) is None
    assert period_revenue_finding(findings, None) is None


# ------------------------------------------------------------------ research


def _research(results, search):
    """Run the research node with scripted extractions and a scripted search."""
    calls = {"findings": 0, "queries": []}

    def findings(schema, messages, model):
        result = results[min(calls["findings"], len(results) - 1)]
        calls["findings"] += 1
        return schema(**result)

    def searching(query, n=5):
        calls["queries"].append(query)
        return search(query)

    writer = FakeChatModel(handlers={
        "_Queries": lambda s, m, mm: s(queries=["datadog q1 2025 earnings", "datadog competitors", "datadog ai"]),
        "_Findings": findings,
    })
    update = make_research_node(make_deps(writer, search=searching))({"company": "Datadog", "quarter": "Q1 2025"})
    return update, calls, writer


def test_searches_that_return_nothing_are_counted_in_the_trace():
    update, _, _ = _research(
        [{"findings": [], "publicly_reports": False}],
        lambda q: [] if "earnings" in q or "ai" in q else [MARKET],
    )
    assert update["trace"] == ["research: 1 sources -> 0 findings (2 of 3 searches returned nothing)"]


def test_a_clean_run_keeps_the_trace_format_the_readme_documents():
    update, _, _ = _research([{"findings": [], "publicly_reports": False}], lambda q: [MARKET])
    assert update["trace"] == ["research: 1 sources -> 0 findings"]


def test_missing_revenue_sends_research_back_for_the_release():
    def search(query):
        return [RELEASE] if "financial results" in query else [MARKET]

    update, calls, _ = _research(
        [
            {"findings": [], "publicly_reports": True, "period_revenue": None},
            {"findings": [Finding(claim="Datadog's Q1 2025 revenue was $761.6 million.",
                                  topic="financials", source_ids=[1])],
             "publicly_reports": True, "period_revenue": 0},
        ],
        search,
    )
    assert calls["findings"] == 2, "extraction re-runs over the new sources"
    assert any("announces first quarter 2025" in q for q in calls["queries"])
    assert update["revenue_finding"] == 0
    assert update["coverage_gaps"] == []
    assert "follow-up search found Q1 2025 revenue" in update["trace"][0]


def test_revenue_still_missing_after_follow_up_is_a_recorded_gap():
    update, calls, _ = _research(
        [{"findings": [], "publicly_reports": True, "period_revenue": None}],
        lambda q: [MARKET],
    )
    assert update["revenue_finding"] is None
    assert update["coverage_gaps"] == [
        "No sourced figure for Datadog's Q1 2025 revenue was found, although Datadog publishes its results."
    ]
    assert "follow-up search did not find Q1 2025 revenue" in update["trace"][0]


def test_a_private_company_is_never_sent_looking_for_revenue_it_does_not_publish():
    """Demanding a figure that does not exist is how a writer is taught to invent one."""
    update, calls, _ = _research(
        [{"findings": [], "publicly_reports": False, "period_revenue": None}],
        lambda q: [MARKET],
    )
    assert len(calls["queries"]) == 3, "no follow-up searches"
    assert calls["findings"] == 1
    assert update["coverage_gaps"] == []


# ------------------------------------------------------------------ the backstop


def test_revenue_in_the_findings_but_not_the_draft_is_a_major_issue():
    draft = "# R\n\n## Financial Performance\n\nGrowth was strong [0].\n"
    (issue,) = check_period_revenue(draft, [REVENUE], 0, "Q1 2025", "Financial Performance")
    assert issue.severity == "major" and issue.section == "Financial Performance"
    assert "$761.6 million" in issue.problem and "[0]" in issue.fix


def test_a_rounded_statement_of_the_revenue_counts():
    draft = "# R\n\n## Financial Performance\n\nRevenue was $762 million [0].\n"
    assert check_period_revenue(draft, [REVENUE], 0, "Q1 2025") == []


def test_no_revenue_finding_raises_nothing_the_writer_could_not_fix():
    assert check_period_revenue("# R\n\n## A\n\nText.\n", [REVENUE], None, "Q1 2025") == []


def test_a_missing_figure_is_sent_to_the_financial_section_not_everywhere():
    def outline(*headings, summary=None):
        return Outline(title="T", sections=[Section(heading=h, purpose="p") for h in headings])

    assert _financial_section(outline("Executive Summary", "Financial Performance", "Risks")) == "Financial Performance"
    assert _financial_section(outline("Market", "Executive Summary", "Risks")) == "Executive Summary"
    assert _financial_section(outline("Market", "Risks")) == "Market"


# ------------------------------------------------------------------ end to end


OUTLINE = Outline(title="Datadog — Q1 2025", sections=[
    Section(heading="Financial Performance", purpose="p"),
    Section(heading="Risks", purpose="p"),
])


def _writer(findings_result, text):
    return FakeChatModel(
        handlers={
            "_Queries": lambda s, m, mm: s(queries=["datadog q1 2025"]),
            "_Findings": lambda s, m, mm: s(**findings_result),
            "Outline": lambda s, m, mm: OUTLINE,
        },
        text_handler=text,
    )


def test_an_incomplete_report_is_never_approved_and_says_why():
    writer = _writer({"findings": [], "publicly_reports": True}, lambda m, mm: "Nothing disclosed.")
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(approved=True)})
    state = run_report(make_deps(writer, reviewer, search=lambda q, n=5: [MARKET]), "Datadog", "Q1 2025")

    assert state["review"].approved is False
    reviews = sum(1 for kind, _ in reviewer.calls if kind == "Review")
    assert reviews == 1, "nothing a revision could fix, so no revision is bought"
    assert "**Not approved.**" in state["draft"] and "**Incomplete.**" in state["draft"]
    assert "No sourced figure for Datadog's Q1 2025 revenue was found" in state["draft"]


def test_a_draft_that_omits_found_revenue_is_revised_until_it_states_it():
    def text(messages, model):
        user = messages[-1]["content"]
        if user.startswith("You are revising"):
            return "Revenue was $761.6 million, up 25% [0]."
        return "Growth was strong."

    writer = _writer(
        {"findings": [REVENUE], "publicly_reports": True, "period_revenue": 0}, text,
    )
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(approved=True)})
    state = run_report(make_deps(writer, reviewer, search=lambda q, n=5: [RELEASE]),
                       "Datadog", "Q1 2025", max_revisions=2)

    revised = [m[-1]["content"].split("Section: ", 1)[1].split("\n", 1)[0]
               for k, m in writer.calls if k == "text" and m[-1]["content"].startswith("You are revising")]
    assert revised == ["Financial Performance"], "only the section that should carry it"
    assert "$761.6 million" in state["draft"]
    assert state["review"].approved is True
