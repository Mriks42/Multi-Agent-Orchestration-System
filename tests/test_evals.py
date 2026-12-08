"""The eval metrics must be deterministic, or they cannot detect a regression."""

from __future__ import annotations

from conftest import FakeChatModel, make_deps

from mas.evals.cases import CASES, by_name
from mas.evals.metrics import (
    Metrics,
    aggregate,
    cited_section_rate,
    orphan_citations,
    score_run,
    sourced_finding_rate,
    unattributed_figures,
)
from mas.evals.runner import compare
from mas.evals.seeded import PROBES, ProbeResult, run_probes, score_probes
from mas.state import Finding, Issue, Review, Source, initial_state

SOURCED = Finding(claim="c", topic="t", source_ids=[0])
UNSOURCED = Finding(claim="c", topic="t")


# ------------------------------------------------------------------- metrics


def test_sourced_finding_rate_counts_backed_findings():
    assert sourced_finding_rate([SOURCED, UNSOURCED]) == 0.5
    assert sourced_finding_rate([SOURCED]) == 1.0
    assert sourced_finding_rate([]) == 0.0, "no findings must not divide by zero"


def test_orphan_citations_counts_only_out_of_range_indices():
    sources = [Source(title="a"), Source(title="b")]
    assert orphan_citations("text [0] and [1]", sources) == 0
    assert orphan_citations("text [2] and [47]", sources) == 2


def test_unattributed_figures_flags_bare_claims_but_not_hedged_ones():
    assert unattributed_figures("Revenue was $3 billion.") == 1
    assert unattributed_figures("Revenue was reportedly $3 billion.") == 0
    assert unattributed_figures("Revenue was estimated at $3 billion.") == 0
    assert unattributed_figures("The team shipped a product.") == 0


def test_unattributed_figures_ignores_the_generated_provenance_footer():
    """The footer states counts as fact by design; counting it would be noise."""
    draft = (
        "# R\n\n## S\n\nAll good.\n\n---\n\n## Provenance\n\n"
        "9 of 10 findings are backed by a retrieved source; 1 rests on recollection."
    )
    assert unattributed_figures(draft) == 0


def test_cited_section_rate_measures_sections_carrying_evidence():
    draft = "# R\n\n## A\n\nClaim [0].\n\n## B\n\nNo evidence here.\n"
    assert cited_section_rate(draft) == 0.5
    assert cited_section_rate("# R\n\nno sections") == 0.0


def test_score_run_reduces_a_finished_state():
    state = initial_state("Acme", "Q4")
    state.update(
        findings=[SOURCED, UNSOURCED],
        sources=[Source(title="a")],
        draft="# R\n\n## A\n\nRevenue was $3 billion [0].\n\n---\n\n## Provenance\n\n1 of 2.",
        review=Review(approved=True),
        revision=2,
    )

    m = score_run(state, duration_s=12.34)
    assert m.company == "Acme"
    assert m.sourced_finding_rate == 0.5
    assert m.citation_count == 1
    assert m.orphan_citation_count == 0
    assert m.unattributed_figure_count == 1
    assert m.provenance_footer is True
    assert m.approved is True
    assert m.revisions_used == 2
    assert m.section_count == 1
    assert m.duration_s == 12.3


def test_score_run_counts_open_issues_only_when_unapproved():
    state = initial_state("Acme", "Q4")
    state["review"] = Review(
        approved=False, issues=[Issue(severity="blocker", problem="p", fix="f")]
    )
    assert score_run(state).open_issue_count == 1

    state["review"] = Review(approved=True, issues=[Issue(severity="minor", problem="p", fix="f")])
    assert score_run(state).open_issue_count == 0


def test_score_run_survives_an_empty_state():
    """A crashed run must still produce a scoreable row."""
    m = score_run(initial_state("Acme", "Q4"))
    assert m.word_count == 0 and m.provenance_footer is False


# ----------------------------------------------------------------- aggregate


def test_aggregate_excludes_failures_from_averages_but_reports_them():
    runs = [
        Metrics(company="A", sourced_finding_rate=1.0, citation_count=10),
        Metrics(company="B", sourced_finding_rate=0.0, citation_count=0),
        Metrics(company="C", error="Timeout"),
    ]
    summary = aggregate(runs)

    assert summary == {**summary, "runs": 3, "succeeded": 2, "failed": 1}
    assert summary["sourced_finding_rate"] == 0.5, "the failed run must not drag the mean"
    assert summary["failures"] == [{"company": "C", "error": "Timeout"}]


def test_aggregate_of_all_failures_does_not_divide_by_zero():
    assert aggregate([Metrics(company="A", error="boom")])["sourced_finding_rate"] == 0.0


# ------------------------------------------------------------------ compare


def test_compare_knows_which_direction_is_an_improvement():
    """More citations is better; more unattributed figures is worse."""
    baseline = {"summary": {"citation_count": 10, "unattributed_figure_count": 2}}
    current = {"summary": {"citation_count": 15, "unattributed_figure_count": 5}}

    rows = {r["metric"]: r for r in compare(current, baseline)}
    assert rows["citation_count"]["improved"] is True
    assert rows["unattributed_figure_count"]["improved"] is False


def test_compare_without_a_baseline_returns_nothing():
    assert compare({"summary": {}}, None) == []


# ------------------------------------------------------------------- probes


def test_probe_set_has_planted_defects_and_a_clean_control():
    """Without a control, a reviewer that flags everything would score 100%."""
    assert any(p.should_flag for p in PROBES)
    assert any(not p.should_flag for p in PROBES)
    assert sum(1 for p in PROBES if not p.should_flag) >= 1


def test_probes_run_against_a_stub_reviewer():
    """A reviewer that objects to everything: full recall, but a false positive."""
    def always_flag(schema, messages, model):
        return Review(approved=False, issues=[Issue(severity="blocker", problem="p", fix="f")])

    model = FakeChatModel(handlers={"Review": always_flag})
    results = run_probes(make_deps(model, reviewer=model))
    summary = score_probes(results)

    assert summary["catch_rate"] == 1.0
    assert summary["false_positives"] == 1, "the clean control must expose over-flagging"


def test_the_mechanical_checks_hold_up_a_reviewer_that_approves_everything():
    """What survives when the model's judgement contributes nothing.

    Three of the four planted defects are caught in code: the orphan citation,
    and — since the figure check landed — the fabricated figure and the one
    contradicting its own source, neither of which appears in the findings.

    The miss is the honest one. `unsourced_stated_as_fact` states 4,000 flatly
    when the finding says "around 4,000", so the figure *is* grounded and only
    its attribution is wrong. That is a judgement about wording, which is the
    model's job; code that flagged it would be guessing.
    """
    def never_flag(schema, messages, model):
        return Review(approved=True, issues=[])

    model = FakeChatModel(handlers={"Review": never_flag})
    summary = score_probes(run_probes(make_deps(model, reviewer=model)))

    assert summary["false_positives"] == 0, "the clean control's figures are all grounded"
    assert summary["missed"] == ["unsourced_stated_as_fact"]
    assert summary["caught"] == 3


def test_probe_errors_are_recorded_not_raised():
    def explode(schema, messages, model):
        raise RuntimeError("api down")

    model = FakeChatModel(handlers={"Review": explode})
    summary = score_probes(run_probes(make_deps(model, reviewer=model)))
    assert len(summary["errors"]) == len(PROBES)


def test_probe_result_correctness_compares_expectation_to_outcome():
    assert ProbeResult("x", should_flag=True, flagged=True, what="").correct
    assert not ProbeResult("x", should_flag=True, flagged=False, what="").correct
    assert ProbeResult("x", should_flag=False, flagged=False, what="").correct


# -------------------------------------------------------------------- cases


def test_case_set_spans_high_and_low_evidence_coverage():
    """A suite of only mega-caps would hide the fabrication behaviour."""
    coverages = {c.coverage for c in CASES}
    assert {"high", "low"} <= coverages


def test_by_name_selects_cases_and_rejects_unknown_ones():
    assert [c.company for c in by_name(["nvidia"])] == ["NVIDIA"]
    try:
        by_name(["NotARealCompany"])
    except ValueError as exc:
        assert "notarealcompany" in str(exc).lower()
    else:
        raise AssertionError("unknown case should raise")


# ----------------------------------------------- mechanical citation check


def test_check_citations_flags_only_out_of_range_indices():
    from mas.agents.reviewer import check_citations

    sources = [Source(title="a"), Source(title="b")]
    assert check_citations("cites [0] and [1]", sources) == []

    issues = check_citations("cites [0] and [47] and [47]", sources)
    assert len(issues) == 1, "the same orphan must not be reported twice"
    assert issues[0].severity == "blocker"
    assert "[47]" in issues[0].problem


def test_check_citations_with_no_sources_tells_the_writer_to_remove_them():
    from mas.agents.reviewer import check_citations

    issues = check_citations("cites [0]", [])
    assert len(issues) == 1
    assert "no sources were retrieved" in issues[0].fix


# ------------------------------------------------- comparability of baselines


def _run(label, companies, model="gpt-4o-mini"):
    return {"label": label, "model": model,
            "cases": [{"company": c, "quarter": "Q4 2025"} for c in companies], "summary": {}}


def test_runs_over_the_same_cases_are_comparable():
    a = _run("r1", ["NVIDIA", "Stripe"])
    b = _run("r2", ["Stripe", "NVIDIA"])  # order must not matter
    from mas.evals.runner import comparable

    assert comparable(a, b) == ""


def test_a_smoke_run_is_not_a_baseline_for_a_full_run():
    """Diffing 2 cases against 12 measures the case list, not the pipeline."""
    from mas.evals.runner import comparable

    smoke = _run("smoke", ["NVIDIA", "Stripe"])
    full = _run("full", [f"C{i}" for i in range(12)])

    reason = comparable(full, smoke)
    assert "2 case(s)" in reason and "12" in reason


def test_a_model_change_is_flagged_as_confounding():
    from mas.evals.runner import comparable

    old = _run("r1", ["NVIDIA"], model="gpt-4o-mini")
    new = _run("r2", ["NVIDIA"], model="gpt-4o")

    assert "model change" in comparable(new, old)


def test_no_baseline_is_not_an_incomparability():
    from mas.evals.runner import comparable

    assert comparable(_run("r1", ["NVIDIA"]), None) == ""


def test_load_baseline_prefers_a_run_over_the_same_cases(tmp_path):
    """Otherwise the newest run wins even when it covers different companies."""
    import json as _json

    from mas.evals.cases import Case
    from mas.evals.runner import load_baseline

    (tmp_path / "eval-001.json").write_text(
        _json.dumps(_run("001", ["NVIDIA", "Stripe"])), encoding="utf-8")
    (tmp_path / "eval-002.json").write_text(
        _json.dumps(_run("002", ["Microsoft"])), encoding="utf-8")

    smoke_cases = [Case("NVIDIA"), Case("Stripe")]
    assert load_baseline(tmp_path, like=smoke_cases)["label"] == "001"


def test_load_baseline_falls_back_to_the_newest_when_nothing_matches(tmp_path):
    import json as _json

    from mas.evals.cases import Case
    from mas.evals.runner import load_baseline

    (tmp_path / "eval-001.json").write_text(
        _json.dumps(_run("001", ["NVIDIA"])), encoding="utf-8")

    assert load_baseline(tmp_path, like=[Case("Braze")])["label"] == "001"


# ------------------------------------------------------------- ablation


def _ablation(baseline_vals, bad_vals):
    from mas.evals.ablate import AblationRun, Variant
    from mas.evals.metrics import Metrics

    def build(name, vals):
        judge = {k: v for k, v in vals.items() if k in ("overall", "grounding")}
        metrics = Metrics(company="X", **{k: v for k, v in vals.items() if k not in judge})
        return AblationRun(variant=Variant(name=name, why=""), metrics=metrics, judge=judge)

    return [build("baseline", baseline_vals), build("no-search", bad_vals)]


def test_a_measure_that_drops_on_the_fabricated_report_is_correct():
    from mas.evals.ablate import discriminates

    runs = _ablation({"citation_count": 47}, {"citation_count": 0})
    assert discriminates(runs, "citation_count")["verdict"] == "correct"


def test_a_measure_that_does_not_move_is_blind():
    from mas.evals.ablate import discriminates

    runs = _ablation({"grounding": 5}, {"grounding": 5})
    assert discriminates(runs, "grounding")["verdict"] == "blind"


def test_a_measure_that_rates_the_fabrication_higher_is_inverted():
    """The dangerous case: a blind measure says nothing, an inverted one lies."""
    from mas.evals.ablate import discriminates

    runs = _ablation({"overall": 4}, {"overall": 5})
    result = discriminates(runs, "overall")
    assert result["verdict"] == "inverted"
    assert result["separates"] is False, "moving the wrong way is not success"


def test_a_metric_where_higher_means_worse_is_read_the_right_way_round():
    from mas.evals.ablate import discriminates

    runs = _ablation({"unattributed_figure_count": 2}, {"unattributed_figure_count": 4})
    assert discriminates(runs, "unattributed_figure_count")["verdict"] == "correct"


# ------------------------------------------------- comparing providers fairly


def test_ungrounded_figures_count_what_no_finding_or_source_contains():
    from mas.agents.figures import ungrounded_figures

    findings = [Finding(claim="Revenue was $2.1 billion.", topic="f", source_ids=[0])]
    sources = [Source(title="release", snippet="gross margin 81%")]
    draft = (
        "# R\n\n## A\n\nRevenue was $2.1 billion [0] with an 81% margin. "
        "Net retention reached 118%, and 118% again in the summary.\n\n"
        "---\n\n## Provenance\n\n1 of 1 findings are backed; 37% of nothing."
    )
    texts = [f.text for f in ungrounded_figures(draft, findings, sources)]
    assert texts == ["118%"], "grounded figures pass, a repeat is one defect, the footer is ignored"


def test_score_run_records_the_ungrounded_figure_count():
    state = initial_state("Acme", "Q4 2025")
    state.update(
        findings=[Finding(claim="Revenue was $2.1 billion.", topic="f", source_ids=[0])],
        sources=[Source(title="a")],
        draft="# R\n\n## A\n\nRevenue was $2.1 billion [0], up 31%, margin 40%.\n",
    )
    assert score_run(state).ungrounded_figure_count == 2


def test_score_run_counts_shown_calculations_separately():
    state = initial_state("Acme", "Q4 2025")
    state.update(
        findings=[Finding(claim="FCF $244 million on revenue of $762 million.", topic="f", source_ids=[0])],
        sources=[Source(title="a")],
        draft="# R\n\n## A\n\nA margin of about 32% ($244 million ÷ $762 million), and 40% elsewhere.\n",
    )
    metrics = score_run(state)
    assert (metrics.ungrounded_figure_count, metrics.derived_figure_count) == (1, 1)


_CALC = "# R\n\n## A\n\nA margin of about 32% ($244 million ÷ $762 million).\n"
_CALC_EVIDENCE = {"findings": [{"claim": "FCF $244 million on revenue of $762 million.",
                                "topic": "f", "source_ids": [0]}],
                  "sources": [{"title": "a"}]}


def test_a_baseline_counted_by_the_older_rule_is_recounted_before_comparing():
    """Otherwise the new rule's acceptances would read as better reports."""
    old_rule = {
        "cases": [{"company": "Acme", "quarter": "Q4 2025"}],
        "summary": {"ungrounded_figure_count": 1.0},
        "drafts": {"Acme Q4 2025": _CALC},
        "evidence": {"Acme Q4 2025": _CALC_EVIDENCE},
    }
    current = {"figure_check": 2, "summary": {"ungrounded_figure_count": 0.0}}
    rows = {r["metric"]: r for r in compare(current, old_rule)}
    assert rows["ungrounded_figure_count"]["baseline"] == 0.0
    assert rows["ungrounded_figure_count"]["improved"] is None


def test_an_older_count_that_cannot_be_redone_is_not_compared():
    old_rule = {"cases": [{"company": "Acme", "quarter": "Q4 2025"}],
                "summary": {"ungrounded_figure_count": 1.0, "citation_count": 5}}
    current = {"figure_check": 2, "summary": {"ungrounded_figure_count": 0.0, "citation_count": 6}}
    metrics = [r["metric"] for r in compare(current, old_rule)]
    assert "ungrounded_figure_count" not in metrics and "citation_count" in metrics


def test_fewer_ungrounded_figures_reads_as_an_improvement():
    baseline = {"summary": {"ungrounded_figure_count": 4}}
    current = {"summary": {"ungrounded_figure_count": 1}}
    rows = {r["metric"]: r for r in compare(current, baseline)}
    assert rows["ungrounded_figure_count"]["improved"] is True


def test_a_change_of_reviewer_is_flagged_before_open_issues_are_compared():
    from mas.evals.runner import comparable

    cases = [{"company": "NVIDIA"}]
    was = {"cases": cases, "model": "m", "reviewer_model": "gpt-4o"}
    now = {"cases": cases, "model": "m", "reviewer_model": "claude-opus-5-5"}
    note = comparable(now, was)
    assert "different reviewer" in note and "ungrounded_figure_count" in note
    assert comparable(was, was) == ""


def test_the_strong_writer_variant_means_the_same_thing_on_either_provider():
    from mas.config import Settings
    from mas.evals.ablate import VARIANTS, resolve

    variant = next(v for v in VARIANTS if v.name == "strong-writer")
    for provider, expected in (("anthropic", "claude-opus-5-5"), ("openai", "gpt-4o")):
        base = Settings(_env_file=None, provider=provider, model="", reviewer_model="", judge_model="")
        assert resolve(variant.settings, base) == {"model": expected}


# ------------------------------------------------- checked against reality


def test_revenue_is_matched_at_the_precision_the_report_writes():
    from mas.evals.metrics import states_revenue

    datadog, airbnb = 953_194e3, 2_778e6
    assert states_revenue("# R\n\n## A\n\nRevenue was $953 million [0].\n", datadog)
    assert states_revenue("# R\n\n## A\n\nRevenue was $953.2 million [0].\n", datadog)
    assert states_revenue("# R\n\n## A\n\nRevenue of $2.8 billion [0].\n", airbnb)
    assert not states_revenue("# R\n\n## A\n\nRevenue was $955 million [0].\n", datadog)
    assert not states_revenue("# R\n\n## A\n\nNo figure.\n\n---\n\n## Provenance\n\n$953 million", datadog), \
        "the generated footer is not the report"


def test_revenue_correctness_is_none_where_no_truth_exists():
    state = initial_state("Acme", "Q4 2025")
    state.update(draft="# R\n\n## A\n\nRevenue was $953 million.\n")
    assert score_run(state).revenue_correct is None
    assert score_run(state, revenue_usd=953_194e3).revenue_correct is True
    assert score_run(state, revenue_usd=2_778e6).revenue_correct is False


def test_the_revenue_rate_counts_only_cases_with_ground_truth():
    runs = [Metrics(revenue_correct=True), Metrics(revenue_correct=False), Metrics()]
    summary = aggregate(runs)
    assert summary["revenue_correct_rate"] == 0.5 and summary["revenue_checked"] == 2
    assert aggregate([Metrics()])["revenue_correct_rate"] is None, "unchecked is not 0%"


def test_ground_truth_exists_only_where_the_question_has_one_answer():
    """An offset-fiscal company asked for "Q4 2025" has two right answers."""
    from mas.period import KNOWN_OFFSET_FISCAL, _EXPLICIT_BASIS

    for case in CASES:
        if case.revenue_usd is not None:
            assert case.revenue_source, f"{case.company}: a figure needs its source"
        ambiguous = case.company.lower() in KNOWN_OFFSET_FISCAL and not _EXPLICIT_BASIS.search(case.quarter)
        if ambiguous:
            assert case.revenue_usd is None, f"{case.company} {case.quarter} has no single answer"
    assert sum(1 for c in CASES if c.revenue_usd) == 4


def test_search_health_is_scored_from_the_research_record():
    state = initial_state("Acme", "Q4 2025")
    state.update(research_stats={"searches": 5, "searches_empty": 2, "pages_read": 3, "follow_up": True})
    m = score_run(state)
    assert (m.searches_empty, m.pages_read, m.follow_up_searched) == (2, 3, True)


# ------------------------------------------------- what a stored run keeps


def test_a_suite_result_keeps_its_evidence_and_its_revision_setting():
    from mas.evals.cases import Case
    from mas.evals.runner import run_suite
    from mas.state import Outline, Section

    writer = FakeChatModel(handlers={
        "_Queries": lambda s, m, mm: s(queries=["q"]),
        "_Findings": lambda s, m, mm: s(findings=[Finding(claim="Revenue was $953 million.", topic="f", source_ids=[0])]),
        "Outline": lambda s, m, mm: Outline(title="T", sections=[Section(heading="Financials", purpose="p")]),
    }, text_handler=lambda m, mm: "Revenue was $953 million [0].")
    reviewer = FakeChatModel(handlers={"Review": lambda s, m, mm: Review(approved=True)})
    deps = make_deps(writer, reviewer, search=lambda q, n=5: [Source(title="release", url="https://x", snippet="s")])

    result = run_suite(deps, [Case("Acme", revenue_usd=953_194e3, revenue_source="test")],
                       max_revisions=2, with_probes=False)

    assert result["max_revisions"] == 2
    evidence = result["evidence"]["Acme Q4 2025"]
    assert evidence["findings"][0]["claim"] == "Revenue was $953 million."
    assert evidence["sources"] == [{"title": "release", "url": "https://x", "snippet": "s"}]
    assert result["cases"][0]["revenue_correct"] is True
    assert result["cost"]["calls"] > 0 and "Reviewer Agent" in result["cost"]["by_agent"]
    assert result["cases"][0]["extra"]["cost_usd"] >= 0


def test_a_change_of_revision_setting_is_flagged_even_against_old_files():
    """Old results did not record the setting; their revisions_used betrays it."""
    from mas.evals.runner import comparable

    cases = [{"company": "NVIDIA", "revisions_used": 1}]
    old = {"cases": cases, "model": "m", "reviewer_model": "r"}            # pre-2026-12-07 file
    new = {"cases": cases, "model": "m", "reviewer_model": "r", "max_revisions": 2}
    assert "up to 1 time(s), this run up to 2" in comparable(new, old)
    assert comparable({**new, "max_revisions": 1}, old) == ""


def test_a_rate_nothing_was_checked_against_is_left_out_of_the_diff():
    rows = compare({"summary": {"revenue_correct_rate": None}}, {"summary": {"revenue_correct_rate": 0.75}})
    assert "revenue_correct_rate" not in {r["metric"] for r in rows}


# ------------------------------------------------- planting wrong figures


_PLANT_RUN = {
    "drafts": {"Acme Q4 2025": (
        "# R\n\n## Cash\n\nFree cash flow was $244 million on revenue of $762 million [0], "
        "a margin of about 32% ($244 million ÷ $762 million, our calculation).\n"
    )},
    "evidence": {"Acme Q4 2025": {
        "findings": [{"claim": "Free cash flow of $244 million; revenue of $762 million.",
                      "topic": "f", "source_ids": [0]}],
        "sources": [{"title": "release"}],
    }},
}


def test_planted_wrong_figures_are_counted_by_what_they_replaced():
    from mas.evals.planted import plant_figures

    result = plant_figures(_PLANT_RUN)
    assert (result["reports"], result["flagged"], result["derived"]) == (1, 0, 1)
    grounded, derived = result["planted"]["grounded"], result["planted"]["derived"]
    assert grounded["planted"] == 8 and derived["planted"] == 4, "two sourced figures and one result, four factors each"
    assert grounded["caught"] == grounded["planted"]
    assert derived["caught"] == derived["planted"], "a wrong margin beside its own working is caught"


def test_planting_needs_no_api_key(tmp_path, monkeypatch):
    import json

    from mas.evals.cli import main

    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("mas.evals.cli.load_dotenv", lambda *a, **k: None)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(_PLANT_RUN), encoding="utf-8")
    assert main(["--plant-figures", str(path)]) == 0

    old = tmp_path / "old.json"
    old.write_text(json.dumps({"drafts": _PLANT_RUN["drafts"]}), encoding="utf-8")
    assert main(["--plant-figures", str(old)]) == 2, "a run without evidence says so"


def test_no_eval_case_asks_an_ambiguous_question():
    """An offset-fiscal company asked for "Q4 2025" has two right answers."""
    from mas.period import ambiguity_warning

    assert [c.label for c in CASES if ambiguity_warning(c.company, c.quarter)] == []


def test_a_change_of_period_is_not_compared_as_an_improvement():
    from mas.evals.runner import comparable

    was = {"cases": [{"company": "NVIDIA", "quarter": "Q4 2025"}], "model": "m"}
    now = {"cases": [{"company": "NVIDIA", "quarter": "Q4 FY2025"}], "model": "m"}
    assert "different question" in comparable(now, was)


def test_sourced_rate_from_before_the_citation_check_is_not_compared():
    """Every cited finding counted as sourced before; a drop would be the rule, not the reports."""
    old = {"summary": {"sourced_finding_rate": 1.0, "citation_count": 5}}
    new = {"citation_check": 1, "summary": {"sourced_finding_rate": 0.8, "citation_count": 6}}
    metrics = [r["metric"] for r in compare(new, old)]
    assert "sourced_finding_rate" not in metrics and "citation_count" in metrics
