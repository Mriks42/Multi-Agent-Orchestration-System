"""What a run actually cost, per agent.

"What does a report cost?" could only ever be estimated here: the call count was
known, the token count was not. This measures both, per agent, so the answer is
read off a run rather than guessed from the pipeline diagram.

Two design choices worth knowing.

**An unpriced model reports no cost, not zero cost.** Model names change and
this table will go stale; a run using a model that is not in it reports its
tokens and says the cost is unknown. Silently charging $0.00 would be a measure
that moves the wrong way -- the thing `mas-ablate` exists to avoid.

**Only the orchestrator's own calls are counted.** In `--distributed` mode the
section drafting happens in `mas-worker` processes with their own Ledger, so a
distributed run under-reports. The totals say so rather than pretending.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass

# USD per 1,000,000 tokens, as (input, output).
#
# Verified against the providers' published pricing rather than recalled: this
# file has the same failure mode as the hosting advice and the fiscal calendar,
# both of which were wrong from memory.
#   OpenAI    developers.openai.com/api/docs/pricing               2026-09-24
#   Anthropic platform.claude.com/docs/en/about-claude/pricing     2026-12-07
# Dated snapshots ("gpt-4o-2024-11-20") are not listed separately and price as
# their base model, which is what the prefix match below is for.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    # Not chosen by default, but what an Opus 5.5 refusal can fall back to, and
    # a fallback that went unpriced would make a total read as a floor.
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
}

PRICES_VERIFIED = "2026-12-07"

# Models whose rate rises once a single request's prompt passes a size: Haiku
# 5.5 costs $0.50 / $2.50 above 100,000 input tokens. This project's prompts sit
# far below that, so the table keeps the base rate -- but a call over the line
# marks its row unpriced, so the total says it is a floor instead of quietly
# under-reporting.
TIERED_ABOVE: dict[str, int] = {
    "claude-haiku-5-5": 100_000,
}


def price_for(model: str) -> tuple[float, float] | None:
    """Rates for a model, or None if this table has never heard of it.

    Longest prefix wins, so "gpt-4o-mini-2024-07-18" matches gpt-4o-mini and not
    the much more expensive gpt-4o.
    """
    matches = [name for name in PRICES if model.startswith(name)]
    return PRICES[max(matches, key=len)] if matches else None


@dataclass(frozen=True)
class Spend:
    """One agent's usage, or a whole run's."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    priced: bool = True
    """False when some model here is missing from PRICES, so cost_usd is a
    floor rather than the answer."""

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Spend") -> "Spend":
        return Spend(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            priced=self.priced and other.priced,
        )


class Ledger:
    """Thread-safe tally of model usage, keyed by agent.

    Thread-safe because it has to be: section drafting fans out across threads
    and every branch records into the same ledger.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # [calls, input tokens, output tokens, calls over a price tier]
        self._rows: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])

    def record(self, agent: str, model: str, input_tokens: int, output_tokens: int) -> None:
        """Add one call. Called once per LLM round-trip."""
        model = model or "unknown"
        input_tokens = int(input_tokens or 0)
        with self._lock:
            row = self._rows[(agent or "unattributed", model)]
            row[0] += 1
            row[1] += input_tokens
            row[2] += int(output_tokens or 0)
            if input_tokens > _tier_limit(model):
                row[3] += 1

    def meter(self, agent: str):
        """A callable the agent layer can use without knowing about Ledger."""
        return lambda model, input_tokens, output_tokens: self.record(
            agent, model, input_tokens, output_tokens
        )

    def by_agent(self) -> dict[str, Spend]:
        """Spend per agent, in the order the agents first spent anything."""
        out: dict[str, Spend] = {}
        with self._lock:
            rows = list(self._rows.items())
        for (agent, model), (calls, inp, out_tok, over) in rows:
            out[agent] = out.get(agent, Spend()) + _spend(model, calls, inp, out_tok, over)
        return out

    def total(self) -> Spend:
        total = Spend()
        for spend in self.by_agent().values():
            total = total + spend
        return total

    def unpriced_models(self) -> set[str]:
        """Models whose cost here is incomplete: not in PRICES at all, or with a
        call past a price tier the table does not model (named as such)."""
        with self._lock:
            rows = list(self._rows.items())
        out = set()
        for (_, model), (*_, over) in rows:
            if price_for(model) is None:
                out.add(model)
            elif over:
                out.add(f"{model} (prompt over {_tier_limit(model):,} tokens)")
        return out

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._rows)


def _tier_limit(model: str) -> float:
    """Prompt size above which `model` costs more than PRICES says, if any."""
    matches = [name for name in TIERED_ABOVE if model.startswith(name)]
    return TIERED_ABOVE[max(matches, key=len)] if matches else float("inf")


def _spend(model: str, calls: int, input_tokens: int, output_tokens: int,
           over_tier: int = 0) -> Spend:
    rates = price_for(model)
    if rates is None:
        return Spend(calls, input_tokens, output_tokens, 0.0, priced=False)
    per_in, per_out = rates
    cost = (input_tokens * per_in + output_tokens * per_out) / 1_000_000
    # Over a tier, the base-rate cost is a floor: still worth showing, but not
    # to be read as the bill.
    return Spend(calls, input_tokens, output_tokens, cost, priced=not over_tier)


def usd_places(amounts) -> int:
    """One precision for a whole column, so its rows visibly sum to its total.

    Picking per row makes a table that does not add up: a run where the
    Reviewer costs $0.026 and the Writer $0.0045 printed "$0.03" beside
    "$0.0045", which reads as $0.0345 against a total of $0.03. Both figures
    were right and the column still looked wrong.

    This shrinks that discrepancy to at most a unit in the last place; it does
    not remove it, and is not meant to. Rounding each row and separately
    rounding their exact sum can disagree -- a Cloudflare run showed rows
    summing to $0.0318 against a total of $0.0317. Forcing agreement means
    printing some row as other than its own rounding, which swaps a visible
    residual for an invisible wrong number.
    """
    return 4 if max([abs(a) for a in amounts] or [0]) < 1 else 2


def format_usd(amount: float, places: int | None = None) -> str:
    """Report sub-cent amounts honestly instead of rounding them to $0.00.

    `places` fixes the precision for a column; left out, it adapts to the one
    value, which is what a figure quoted on its own wants.
    """
    if places is None:
        places = 4 if amount and abs(amount) < 0.01 else 2
    return f"${amount:.{places}f}"
