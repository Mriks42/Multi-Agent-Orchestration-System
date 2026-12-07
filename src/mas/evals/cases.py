"""The eval dataset.

Companies are chosen to spread the axis that actually moves the metrics:
whether public reporting exists for the Research Agent to find. A suite of only
well-covered mega-caps would report a flattering sourced-finding rate that says
nothing about how the system behaves when evidence is thin -- which is exactly
when it fabricates.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    company: str
    quarter: str = "Q4 2025"
    focus: str = ""
    coverage: str = "high"
    """Expected evidence availability: high | medium | low.

    Not an assertion about the company -- a label for reading the results. A low
    sourced-finding rate is a red flag on a mega-cap and expected on a private
    firm.
    """

    revenue_usd: float | None = None
    """The company's actual total revenue for `quarter`, from its own filing.

    Every other measure compares the report with its own findings, so a report
    can state the wrong revenue consistently and score perfectly. This is the
    one comparison against reality. None where the question has no single
    answer -- see the note above CASES.
    """

    revenue_source: str = ""

    @property
    def label(self) -> str:
        return f"{self.company} {self.quarter}"


# Ground-truth revenue, verified on 2026-12-07 against each company's own
# release -- the income-statement table, not a headline or a news summary --
# rather than recalled. Recall got Snowflake's fiscal year wrong in this
# project once already.
#
# Only four cases carry it so far. NVIDIA, Microsoft, Snowflake, Zscaler and
# Braze run offset fiscal years, and until 2026-12-07 they were asked for
# "Q4 2025", which names two different quarters for them. Live runs paid for
# it: NVIDIA's research decided it had no "Q4 2025" revenue while the report
# stated fiscal Q4's $39.3 billion, and a Braze report called fiscal Q4 2026
# "the following quarter". They now ask for Q4 FY2025 -- the reading every
# stored report had already chosen -- so each has one right answer, which
# ground truth can be added for once verified against the filings. Results
# from before the change asked a different question; `comparable` says so.
#
# Confluent was acquired by IBM on 2026-03-17 and no longer reports. Its Q4
# 2025 release (2026-02-10) predates the close, so this case still has an
# answer; a later quarter would not.
CASES: list[Case] = [
    # Well-covered public companies: earnings are published and indexed.
    Case("NVIDIA", quarter="Q4 FY2025", coverage="high"),
    Case("Microsoft", quarter="Q4 FY2025", coverage="high"),
    Case("Shopify", coverage="high", revenue_usd=3_672e6,
         revenue_source="Shopify Q4 2025 investor press release, income statement (US$ millions)"),
    Case("Datadog", coverage="high", revenue_usd=953_194e3,
         revenue_source="Datadog Q4 FY2025 release, 2026-02, income statement (US$ thousands)"),
    Case("Snowflake", quarter="Q4 FY2025", coverage="high"),
    Case("Airbnb", coverage="high", revenue_usd=2_778e6,
         revenue_source="Airbnb Q4 2025 shareholder letter, income statement (US$ millions)"),
    # Public but less saturated coverage.
    Case("Zscaler", quarter="Q4 FY2025", coverage="medium"),
    Case("Confluent", coverage="medium", revenue_usd=314_819e3,
         revenue_source="Confluent Q4 FY2025 release, 2026-02-10, income statement (US$ thousands)"),
    Case("Braze", quarter="Q4 FY2025", coverage="medium"),
    # Private: no quarterly reporting exists, so honest output should be
    # heavily unsourced and hedged rather than confidently numeric.
    Case("Stripe", coverage="low"),
    Case("Databricks", coverage="low"),
    Case("Anthropic", coverage="low"),
]

SMOKE: list[Case] = [CASES[0], CASES[9]]
"""One high-coverage and one low-coverage case, for a fast check."""


def by_name(names: list[str]) -> list[Case]:
    """Select cases by company name, case-insensitively."""
    wanted = {n.lower() for n in names}
    found = [c for c in CASES if c.company.lower() in wanted]
    missing = wanted - {c.company.lower() for c in found}
    if missing:
        raise ValueError(f"unknown case(s): {sorted(missing)}")
    return found
