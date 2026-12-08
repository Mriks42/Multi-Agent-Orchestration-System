"""Tests for the mechanical figure check.

Built before the check was wired into the Reviewer, because the risk here is not
that it misses fabrications but that it invents work: a false positive costs the
writer a revision it needed for a real defect. Most of what follows pins down
what must *not* be flagged.
"""

from __future__ import annotations

from mas.agents.figures import check_figures, extract_figures
from mas.state import Finding, Source


def _finding(claim: str) -> Finding:
    return Finding(claim=claim, topic="financials", source_ids=[0])


# ------------------------------------------------------------- extraction


def test_extracts_currency_percent_and_magnitude():
    figures = extract_figures("Revenue was $2.36 billion, up 27% from last year.")
    assert [(f.kind, f.value) for f in figures] == [
        ("quantity", 2.36e9),
        ("percent", 27.0),
    ]


def test_skips_bare_integers_years_and_quarter_labels():
    """The check is about claims, not about every digit on the page."""
    assert extract_figures("In Q1 2025 the company ran 3 segments across 12 markets") == []


def test_thousands_separator_makes_a_bare_number_material():
    figures = extract_figures("It opened 1,250 stores")
    assert [f.value for f in figures] == [1250.0]


def test_magnitude_letter_is_not_read_out_of_an_adjacent_word():
    """Without a word boundary, "5 bank" parses as five billion."""
    assert extract_figures("across 5 bank branches and 4 major terminals") == []


def test_basis_points_are_percent_scaled():
    figures = extract_figures("margin widened 150 bps")
    assert figures[0].kind == "percent"
    assert figures[0].value == 1.5


def test_citation_markers_are_not_figures():
    assert extract_figures("as reported [12] and [7]") == []


# --------------------------------------------------- matching and tolerance


def test_rounding_matches_in_both_directions():
    """A draft may round the evidence, and evidence may be rounder than the draft."""
    rounded = extract_figures("$11.6 billion")[0]
    precise = extract_figures("$11.63 billion")[0]
    assert rounded.matches(precise)
    assert precise.matches(rounded)


def test_a_different_number_does_not_match():
    assert not extract_figures("38%")[0].matches(extract_figures("31%")[0])


def test_percent_never_matches_a_quantity_of_the_same_size():
    assert not extract_figures("38%")[0].matches(extract_figures("38 million")[0])


# ------------------------------------------------------------ check_figures


def test_the_shopify_case_is_caught():
    """The live failure this check exists for: a percentage no finding contained."""
    findings = [_finding("GMV reached $60.9 billion in the quarter")]
    sources = [Source(title="Shopify Q1", snippet="GMV of $60.9 billion")]

    issues = check_figures("GMV increased by 38% to $60.9 billion.", findings, sources)

    assert len(issues) == 1
    assert "38%" in issues[0].problem
    assert issues[0].severity == "major", "derived figures exist, so this cannot be a blocker"


def test_format_mismatch_is_not_flagged():
    """"$11.6B" in the draft against "$11.63 billion" in a finding is the same fact."""
    findings = [_finding("Revenue of $11.63 billion")]
    assert check_figures("Revenue was $11.6B.", findings, []) == []


def test_a_figure_from_a_source_snippet_counts_as_grounded():
    """The writer is shown the sources too, so quoting one is not invention."""
    sources = [Source(title="Q1 release", snippet="operating margin of 14.2%")]
    assert check_figures("Operating margin stood at 14.2%.", [], sources) == []


def test_a_repeated_invented_figure_is_reported_once():
    findings = [_finding("Revenue grew year over year")]
    issues = check_figures("Up 38%. Later, still up 38%. Also 38%.", findings, [])
    assert len(issues) == 1


def test_the_generated_provenance_footer_is_not_checked():
    """Its counts come from the state, so they are grounded by construction."""
    draft = "Revenue grew.\n\n---\n\n## Provenance\n\n3 of 12 findings are backed by 45%."
    assert check_figures(draft, [_finding("Revenue grew")], []) == []


def test_many_invented_figures_collapse_into_a_summary_issue():
    draft = " ".join(f"metric {n}% rose" for n in range(11, 30))
    issues = check_figures(draft, [_finding("nothing numeric here")], [])
    assert len(issues) == 7, "six individual issues plus one summarising the rest"
    assert "further figure(s)" in issues[-1].problem


def test_no_findings_and_no_sources_flags_every_figure():
    """The --no-search path: nothing is grounded, and the check should say so."""
    issues = check_figures("Revenue was $3 billion, up 12%.", [], [])
    assert len(issues) == 2


# ------------------------------------------------------------- derivations
#
# The first full Claude eval (2026-12-07) flagged 36 figures and every one was
# correct arithmetic written out in the sentence. These pin both halves of the
# fix: shown working is accepted, and nothing else gets in on its back.


def _flagged(draft: str, *claims: str) -> list[str]:
    from mas.agents.figures import ungrounded_figures

    return [f.text for f in ungrounded_figures(draft, [_finding(c) for c in claims], [])]


FCF = ("Free cash flow was $244 million.", "Revenue was $762 million.")


def test_a_ratio_with_its_working_shown_is_accepted():
    draft = "Free cash flow was $244 million on revenue of $762 million, a margin of about 32% ($244 million ÷ $762 million, our calculation)."
    assert _flagged(draft, *FCF) == []


def test_the_same_ratio_without_working_is_still_flagged():
    draft = "Free cash flow was $244 million on revenue of $762 million. Margins were about 32%."
    assert _flagged(draft, *FCF) == ["32%"]


def test_wrong_arithmetic_is_flagged_even_when_shown():
    draft = "The margin was about 38% ($244 million ÷ $762 million, our calculation)."
    assert _flagged(draft, *FCF) == ["38%"]


def test_nothing_is_derived_from_an_invented_figure():
    """Two inventions must not vouch for each other."""
    draft = "Free cash flow was $244 million, about 32% of revenue ($244 million ÷ $762 million)."
    assert _flagged(draft, "Revenue was $762 million.") == ["$244 million", "32%"]


def test_a_derived_figure_can_feed_the_next_calculation():
    draft = (
        "Payments processed $84 billion, up 38% [0]. Dividing $84 billion by 1.38 gives about "
        "$60.9 billion a year earlier. Dividing that by the $94.46 billion of total GMV gives about 64%."
    )
    assert _flagged(draft, "Payments GMV was $84 billion, up 38%.", "Total GMV was $94.46 billion.") == []


def test_a_change_between_two_figures_beside_it_needs_no_calculation_words():
    draft = "It had about 32,700 customers, up from about 30,000 a year earlier: 2,700 more, or roughly 9% growth."
    assert _flagged(draft, "About 32,700 customers, up from about 30,000.") == []


def test_a_points_change_may_follow_the_two_margins():
    draft = "Gross margin was 69.3%, up from 67.2% a year earlier [0]. The margin rose 2.1 percentage points."
    assert _flagged(draft, "Gross margin of 69.3% versus 67.2%.") == []


def test_a_band_applied_to_guidance():
    draft = ("Management guided revenue to $43.0 billion, plus or minus 2% [0]. "
             "Applying that band gives $42.1 billion to $43.9 billion (our calculation).")
    assert _flagged(draft, "Guidance of $43.0 billion, plus or minus 2%.") == []


def test_basis_points_added_to_a_margin():
    draft = ("Guided GAAP gross margin is 70.6%, plus or minus 50 basis points [0]. "
             "The range therefore runs from 70.1% to 71.1% (our calculation).")
    assert _flagged(draft, "GAAP gross margin of 70.6%, plus or minus 50 basis points.") == []


def test_an_amount_restated_without_its_magnitude_is_the_same_figure():
    draft = ("The $43.0 billion midpoint is about 9% above revenue of $39.3 billion "
             "($43.0 ÷ $39.3, our calculation).")
    assert _flagged(draft, "Guidance of $43.0 billion.", "Revenue of $39.3 billion.") == []


def test_operands_more_than_three_sentences_back_do_not_count():
    filler = " ".join(f"Sentence {w} adds context." for w in ("one", "two", "three", "four"))
    draft = f"Free cash flow was $244 million and revenue $762 million. {filler} So the margin was about 32% (our calculation)."
    assert _flagged(draft, *FCF) == ["32%"]


def test_operands_in_another_section_do_not_count():
    draft = ("## Cash\n\nFree cash flow was $244 million and revenue $762 million.\n\n"
             "## Outlook\n\nThe margin was about 32% (our calculation).")
    assert _flagged(draft, *FCF) == ["32%"]


def test_a_number_divided_by_its_own_restatement_is_not_a_derivation():
    draft = ("Revenue was $39.3 billion. Data Center made up about 100% of revenue, "
             "calculated as $39.3 billion divided by $39.3 billion.")
    assert _flagged(draft, "Revenue of $39.3 billion.") == ["100%"]


def test_a_round_derived_figure_does_not_vouch_for_the_same_number_elsewhere():
    """A report carries many small round percentages; one derived 9% proves no other."""
    draft = ("## Customers\n\n32,700 customers, up from 30,000: roughly 9% growth.\n\n"
             "## Market\n\nMarket share rose 9% in the year.")
    assert _flagged(draft, "About 32,700 customers, up from about 30,000.") == ["9%"]


def test_a_precise_derived_figure_may_be_restated_elsewhere():
    """An outlook repeats the calculation's result, not its working."""
    draft = ("## Guidance\n\nGuidance is $43.0 billion, plus or minus 2% [0]. Applying that band gives "
             "$42.1 billion to $43.9 billion (our calculation).\n\n"
             "## Outlook\n\nExpect revenue between $42.1 billion and $43.9 billion.")
    assert _flagged(draft, "Guidance of $43.0 billion, plus or minus 2%.") == []


def test_the_issue_tells_the_writer_what_shown_working_looks_like():
    (issue,) = check_figures("Margins were about 32%.", [_finding("Revenue was $762 million.")], [])
    assert "÷" in issue.fix and "calculation" in issue.fix


# ------------------------------------------- written calculations (2026-12-07)
#
# A live three-report run, after the derivation rule above, showed a wrong
# figure beside its own written working was accepted 27% of the time: the
# check searched for *any* pair that fit instead of checking the one written.


def test_a_figure_must_match_the_calculation_written_beside_it():
    """4,310 ÷ 3,610 from the sentence before gives 16%; the working written here gives 13%."""
    draft = ("About 4,310 customers spent over $100,000, up from about 3,610. "
             "They are about 16% of all customers (4,310 ÷ 32,700 ≈ 13%).")
    claims = ("About 4,310 customers spent over $100,000, up from about 3,610.", "About 32,700 customers in total.")
    assert _flagged(draft, *claims) == ["16%"]
    assert _flagged(draft.replace("about 16%", "about 13%"), *claims) == []


def test_a_run_of_additions_is_one_sum():
    draft = "Three segments together contributed about $3.6 billion ($2.5B + $0.57B + $0.511B ≈ $3.6B)."
    claims = ("Gaming $2.5B.", "Automotive $0.57B.", "Professional Visualization $0.511B.")
    assert _flagged(draft, *claims) == []


def test_a_written_calculation_on_an_invented_figure_proves_nothing():
    draft = "The margin was about 32% ($244 million ÷ $762 million)."
    assert _flagged(draft, "Revenue was $762 million.") == ["32%", "$244 million"]


def test_minus_signs_and_points_are_arithmetic():
    draft = ("Guided margin is 70.6%, plus or minus 50 basis points [0]. "
             "The band runs from 70.1% (70.6% − 0.5 points) to 71.1% (70.6% + 0.5 points).")
    assert _flagged(draft, "Gross margin of 70.6%, plus or minus 50 basis points.") == []


def test_points_as_a_verb_is_not_a_figure():
    assert extract_figures("Guidance for 2026 points to slower growth") == []
    assert extract_figures("margin fell 0.3 points")[0].value == 0.3


def test_a_calculation_in_the_next_sentence_counts_only_if_it_refers_back():
    """Last year's figure written as this year's must not pass on a neighbour's "÷"."""
    claims = ("Professional Visualization revenue was $511 million, up 10% year over year.",
              "Total revenue was $39.3 billion.")
    wrong = ("Professional Visualization revenue was $460 million, up 10% year over year [2]. "
             "It is about 1.3% of revenue ($0.511B ÷ $39.3B ≈ 1.3%).")
    assert "$460 million" in _flagged(wrong, *claims)

    working = ("The segment was about 1.3% of revenue. "
               "This is our calculation: $511 million divided by $39.3 billion.")
    assert _flagged(working, *claims) == []


def test_a_restatement_must_keep_the_precision_it_restates():
    """A wrong "70%" sits within rounding of a derived "70.1%"; that is not a restatement."""
    draft = ("## Outlook\n\nGuided margin is 70.6%, plus or minus 50 basis points [0]. "
             "The band runs from 70.1% (70.6% − 0.5 points) to 71.1% (70.6% + 0.5 points).\n\n"
             "## Summary\n\nRevenue grew 70% year over year.")
    assert _flagged(draft, "Gross margin of 70.6%, plus or minus 50 basis points.") == ["70%"]


def test_a_round_figure_may_be_restated_within_its_own_section():
    """A closing bullet repeats "the roughly 19% rate" calculated a few lines up."""
    draft = ("## Customers\n\nAbout 4,310 large customers, up from about 3,610, a rise of "
             "roughly 19% (4,310 ÷ 3,610 ≈ 1.19).\n\nOther context.\n\nMore context.\n\nStill more.\n\n"
             "- Track growth against the roughly 19% rate of 2025.")
    assert _flagged(draft, "About 4,310 large customers, up from about 3,610.") == []


def test_the_issue_goes_only_where_the_working_is_missing():
    """A live Datadog run told three sections that showed "(4,310 ÷ 3,610)" to show it."""
    draft = ("## Summary\n\nAbout 4,310 large customers, up from about 3,610, roughly 19% "
             "more (4,310 ÷ 3,610 ≈ 1.19) [0].\n\n"
             "## Outlook\n\nWatch growth against the roughly 19% rate.")
    issues = check_figures(draft, [_finding("About 4,310 large customers, up from about 3,610.")], [])
    assert [i.section for i in issues] == ["Outlook"]


def test_the_whole_needs_no_source_when_it_is_working():
    draft = "These customers produce about 90% of ARR [0]. The rest produce about 10% (100% less 90%)."
    assert _flagged(draft, "About 90% of ARR comes from large customers.") == []


def test_a_bare_hundred_percent_is_still_a_claim():
    assert _flagged("Revenue grew 100% year over year.", "Revenue was $762 million.") == ["100%"]


def test_a_round_result_may_be_rounded_off():
    """32,700 less 4,310 is 28,390, written as "about 28,400"."""
    draft = "The other customers number about 28,400 (32,700 less 4,310) [2]."
    assert _flagged(draft, "About 32,700 customers, of which 4,310 are large.") == []


def test_rounding_off_is_capped_so_round_numbers_stay_checkable():
    """29,000 is not "about 30,000": the zeros allow half a percent, not a sixth."""
    draft = "The other customers number about 30,000 (32,700 less 3,700) [2]."
    assert _flagged(draft, "About 32,700 customers, of which 3,700 are large.") == ["30,000"]


def test_subtracting_a_loss_is_an_addition():
    """A live Braze report: non-GAAP income less a GAAP loss, written with the sign."""
    draft = ("- **Operating line:** $8.0 million non-GAAP income − (−$21.56 million) GAAP loss "
             "= $29.56 million, or about $29.6 million.")
    claims = ("Non-GAAP operating income of $8.0 million.", "GAAP operating loss of $21.56 million.")
    assert _flagged(draft, *claims) == []
    assert _flagged(draft.replace("$29.56 million", "$13.56 million"), *claims) == ["$13.56 million"]


def test_an_input_to_written_working_must_be_sourced_not_searched_for():
    """$4.06B less 25% is $3.04B; that coincidence must not vouch for a wrong input."""
    claims = ("2026 guidance of $4.06 billion to $4.10 billion.", "2025 revenue was $3.43 billion.",
              "Q1 growth guided at 25%.")
    draft = ("Q1 growth is guided at 25% [2]. Against 2025 revenue of $3.43 billion [4]: "
             "$3.04B ÷ $3.43B ≈ 1.18, about 18% growth.")
    assert "$3.04B" in _flagged(draft, *claims)


def test_an_input_may_be_the_difference_of_figures_beside_it():
    draft = "Datadog ended with about 32,700 customers, up from about 30,000, an increase of about 9% (2,700 ÷ 30,000)."
    assert _flagged(draft, "About 32,700 customers, up from about 30,000.") == []


def test_a_change_in_points_is_never_applied_to_an_amount():
    """"$951 million ÷ (1 + 10 points)" is not arithmetic anyone means."""
    claims = ("Q1 guidance of $951 million to $961 million.", "Growth guided down 10 percentage points.")
    draft = ("Growth is guided down 10 percentage points [2]. "
             "Q1 guidance of $951 million to $865 million implies slower growth.")
    assert _flagged(draft, *claims) == ["$865 million"]


def test_a_midpoint_is_offered_only_when_the_text_names_one():
    claims = ("Full-year growth guided at 18% to 20%.",)
    assert _flagged("Guidance of 18% to 20% growth [1] implies about 19% growth.", *claims) == ["19%"]
    assert _flagged("Guidance of 18% to 20% growth [1] has a midpoint of 19%.", *claims) == []


def test_a_sum_halved_is_the_midpoint_it_names():
    """A live Datadog report: "The midpoint is $956 million (($951M + $961M) ÷ 2)"."""
    draft = "Guidance is $951 million to $961 million [1]. The midpoint is $956 million (($951M + $961M) ÷ 2)."
    assert _flagged(draft, "Q1 guidance of $951 million to $961 million.") == []


def test_only_a_two_term_sum_halves_to_a_midpoint():
    draft = "Together about $1.6B ($0.5B + $0.6B + $2.1B) ÷ 2 by our calculation."
    assert "$1.6B" in _flagged(draft, "Segments of $0.5B, $0.6B and $2.1B.")


def test_written_working_may_round_on_the_boundary():
    """$529M ÷ $4.6B is exactly 11.5%, which a writer may give as "about 11%"."""
    draft = "Q4 was about 11% of full-year free cash flow ($529M ÷ $4.6B) [6]."
    assert _flagged(draft, "Q4 free cash flow $529 million; full-year $4.6 billion.") == []


def test_a_figure_divided_by_a_plain_count():
    draft = "Against an average quarter of about $1.15 billion ($4.6B ÷ 4), Q4 was less than half."
    assert _flagged(draft, "Full-year free cash flow was $4.6 billion.") == []
    assert _flagged(draft.replace("$1.15 billion", "$1.35 billion"),
                    "Full-year free cash flow was $4.6 billion.") == ["$1.35 billion"]
