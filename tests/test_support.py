"""A citation must point at a source that says the thing cited.

An approved Datadog report called a non-GAAP operating margin GAAP. The finding
behind it cited a transcript whose retrieved text did not say GAAP, and every
check downstream trusted the citation. These tests pin the check that now runs
on each finding before anything downstream sees it.
"""

from __future__ import annotations

from conftest import FakeChatModel, make_deps

from mas.agents.support import BASIS_NOTE, check_support
from mas.state import Finding, Source

TRANSCRIPT = Source(title="Datadog Q4 2025 earnings call transcript",
                    snippet="Revenue was $953 million, an increase of 29% year-over-year.")
RELEASE = Source(title="Datadog Q4 2025 release",
                 snippet="GAAP operating income was $9 million; GAAP operating margin was 1%. "
                         "Non-GAAP operating income was $230 million; non-GAAP operating margin was 24%.")


def _one(claim, sources, ids=(0,)):
    (finding,), support = check_support([Finding(claim=claim, topic="f", source_ids=list(ids))], sources)
    return finding, support


def test_a_figure_no_source_states_is_not_sourced_whatever_the_citation_says():
    """The Datadog case: $230 million cited to a page that only gave revenue."""
    finding, support = _one("Q4 2025 GAAP operating income was $230 million, a 24% operating margin.",
                            [TRANSCRIPT])
    assert finding.source_ids == [] and finding.confidence == "low"
    assert support.unsourced == 1


def test_a_figure_stated_by_another_source_is_re_cited_to_it():
    finding, support = _one("Q4 2025 non-GAAP operating income was $230 million.", [TRANSCRIPT, RELEASE])
    assert finding.source_ids == [0, 1] and support.recited == 1


def test_the_page_research_read_counts_not_only_the_snippet():
    page = Source(title="Q4 transcript", snippet="Revenue was $953 million.",
                  content="Operating income was $230 million, or a 24% operating margin.")
    finding, support = _one("Operating income was $230 million, a 24% margin.", [page])
    assert finding.source_ids == [0] and support.unsourced == 0


def test_a_finding_that_shows_its_arithmetic_on_cited_figures_is_supported():
    finding, _ = _one("Free cash flow was about 31% of revenue ($291 million ÷ $953 million).",
                      [Source(title="release", snippet="Revenue $953 million; free cash flow $291 million.")])
    assert finding.source_ids == [0]


def test_a_gaap_label_the_source_never_uses_is_marked():
    """Calls say "non-GAAP" once and then quote figures bare."""
    page = Source(title="Q4 transcript", snippet="Revenue was $953 million.",
                  content="Operating income was $230 million, or a 24% operating margin.")
    finding, support = _one("GAAP operating income was $230 million, a 24% margin.", [page])
    assert finding.claim.endswith(BASIS_NOTE) and finding.source_ids == [0]
    assert support.basis_unstated == 1


def test_non_gaap_in_the_source_does_not_vouch_for_a_gaap_label():
    only_non = Source(title="summary", snippet="Non-GAAP operating income was $230 million, a 24% margin.")
    finding, _ = _one("GAAP operating income was $230 million, a 24% margin.", [only_non])
    assert finding.claim.endswith(BASIS_NOTE)


def test_a_non_gaap_claim_or_a_source_that_says_gaap_is_left_alone():
    assert not _one("Non-GAAP operating income was $230 million.", [RELEASE])[0].claim.endswith(BASIS_NOTE)
    assert not _one("GAAP operating income was $9 million.", [RELEASE])[0].claim.endswith(BASIS_NOTE)


def test_an_unsourced_finding_is_passed_through_untouched():
    finding = Finding(claim="Headcount is reportedly near 6,000.", topic="ops", confidence="low")
    (out,), support = check_support([finding], [TRANSCRIPT])
    assert out == finding and support.note() == ""


def test_research_unsources_what_its_citations_do_not_state_and_says_so():
    from mas.agents.research import make_research_node

    writer = FakeChatModel(handlers={
        "_Queries": lambda s, m, mm: s(queries=["datadog q4 2025"]),
        "_Findings": lambda s, m, mm: s(findings=[
            Finding(claim="Revenue was $953 million, up 29%.", topic="f", source_ids=[0]),
            Finding(claim="GAAP operating income was $230 million.", topic="f", source_ids=[0]),
        ]),
    })
    update = make_research_node(make_deps(writer, search=lambda q, n=5: [TRANSCRIPT]))(
        {"company": "Datadog", "quarter": "Q4 2025"})

    assert [f.source_ids for f in update["findings"]] == [[0], []]
    assert update["research_stats"]["findings_unsourced"] == 1
    assert "cited sources that do not state them" in update["trace"][0]


def test_the_eval_keeps_the_page_text_research_was_shown():
    from mas.evals.runner import evidence_of

    page = Source(title="t", snippet="s", content="Operating income was $230 million.")
    assert evidence_of({"sources": [page, Source(title="u")]})["sources"] == [
        {"title": "t", "url": "", "snippet": "s", "content": "Operating income was $230 million."},
        {"title": "u", "url": "", "snippet": ""},
    ]


def test_a_profit_figure_with_no_basis_anywhere_is_marked():
    """The next Datadog run: "operating income was $230 million", bare, from a bare sentence."""
    page = Source(title="Q4 transcript", snippet="Revenue was $953 million.",
                  content="Our Q4 operating income was $230 million for a 24% operating margin.")
    finding, support = _one("Q4 2025 operating income was $230 million, a 24% operating margin.", [page])
    assert finding.claim.endswith(BASIS_NOTE) and support.basis_unstated == 1


def test_a_profit_figure_whose_source_sentence_names_the_basis_is_left_alone():
    finding, _ = _one("Q4 2025 operating income was $9 million, a 1% margin.", [RELEASE])
    assert not finding.claim.endswith(BASIS_NOTE)


def test_research_saying_basis_not_stated_needs_no_note():
    page = Source(title="t", snippet="Our Q4 operating income was $230 million.")
    finding, _ = _one("Operating income was $230 million (basis not stated).", [page])
    assert not finding.claim.endswith(BASIS_NOTE)


def test_saying_the_basis_is_unknown_is_not_claiming_gaap():
    """An Airbnb finding carried research's own "(GAAP/non-GAAP label not stated)"."""
    src = Source(title="release", snippet="Adjusted EBITDA was $786 million, a 28% margin.")
    finding, _ = _one("Adjusted EBITDA was $786 million (GAAP/non-GAAP label not stated).", [src])
    assert not finding.claim.endswith(BASIS_NOTE)


def test_bare_net_income_is_gaap_by_convention_and_needs_no_note():
    src = Source(title="letter", snippet="Net income was $341 million, reduced by $90 million of tax matters.")
    finding, _ = _one("Net income was $341 million, reduced by $90 million of tax matters.", [src])
    assert not finding.claim.endswith(BASIS_NOTE)
