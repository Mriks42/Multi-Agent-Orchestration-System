"""LLM-as-judge: the quality signal the deterministic metrics cannot provide.

Metrics in `metrics.py` measure form and provenance. They cannot tell you
whether a section fulfils its purpose, whether the analysis is specific or
generic, or whether two sections repeat each other -- which is what a research
report is actually judged on. That needs a model.

A judge is only worth having if it is built against its own failure modes:

* **Verbosity bias** -- longer answers score higher. The rubric states outright
  that length is not quality, and `word_count` is reported alongside so a score
  that tracks length is visible rather than hidden.
* **Position bias** -- in a pairwise comparison the first option wins more
  often. Every comparison is run twice with the order swapped; a result that
  flips is recorded as a tie rather than a win.
* **Self-preference** -- a model rates text from its own family higher. By
  default the judge and the writer come from the same provider, which is a
  reason to trust pairwise deltas over absolute scores. `MAS_JUDGE_MODEL` can
  put the judge on the other provider, and a comparison *between* providers
  should do exactly that: one fixed judge for both sides.
* **Drift** -- the judge is pinned to an explicit model, so a score change means
  the reports changed, not the judge. On OpenAI it also runs at temperature 0.
  Current Claude models accept no sampling parameters, so a Claude judge is
  pinned by model id alone and repeat scores of one report can vary slightly.

And the step that is usually skipped: `agreement()` scores the judge against
human labels. An unvalidated judge produces numbers that feel rigorous and mean
nothing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from ..deps import Deps
from .metrics import _body

log = logging.getLogger(__name__)

CRITERIA = {
    "grounding": "Every substantive claim is traceable to a finding below, cited "
                 "as [n]. A confident, fluent claim with no finding behind it is "
                 "the WORST case, not a neutral one -- score it low however well "
                 "it reads. Claims from UNSOURCED findings must be hedged.",
    "purpose_fit": "Each section does the job its heading promises, with no drift "
                   "into other sections' material.",
    "non_redundancy": "Sections do not restate each other. The same figure or point "
                      "is not re-explained in multiple places.",
    "specificity": "Concrete figures, dates and named entities rather than generic "
                   "business language that would fit any company.",
    "usefulness": "An analyst reading this would come away able to act, not merely "
                  "informed that the company exists.",
}

SCALE = """Score each criterion 1-5:
  1 = fails outright
  2 = weak, would need rewriting
  3 = acceptable but unremarkable
  4 = good, minor faults only
  5 = could go to a client unchanged with nothing you would alter

Use the whole range. Most competent drafts are a 3; 4 is genuinely good and 5
should be rare. If you find yourself giving the same score to every criterion,
you are describing your impression of the report rather than scoring the rubric
-- go back and separate them.

Length is NOT quality. A short report that does its job scores higher than a
long one that pads. Do not reward volume."""

ANCHORS = """Worked examples, so the numbers mean the same thing each time.

non_redundancy = 2
  Executive Summary: "Revenue was $2.1B, up 27% year over year [0]."
  Financial Performance: "Revenue for the quarter was $2.1B, a 27% increase [0]."
  Outlook: "Following revenue of $2.1B and 27% growth [0], the company..."
  -> the same figure restated three times as though each were new.

non_redundancy = 3
  The summary re-states two headline figures that appear later in full, but
  every other section covers distinct ground.

non_redundancy = 5
  The summary names what the sections establish and points to them --
  "margins held despite the pricing pressure described below" -- without
  repeating any figure the body already gives.

grounding = 2
  "Revenue was $3.1 billion and margins expanded significantly." Neither
  figure carries a citation and no finding supports them.

grounding = 5
  Every figure carries [n]. Where the findings are marked UNSOURCED, the text
  says "reportedly around $4,000" rather than stating it flatly.

specificity = 2
  "The company is well positioned in a competitive market and continues to
  execute against its strategy." True of any company in any quarter.

specificity = 5
  "Data centre revenue rose 18% sequentially and more than doubled year over
  year [21], now 88% of total revenue."
"""

SYSTEM = (
    "You are a demanding editor of market research. You judge against the rubric "
    "given, not against your own taste, and you justify each score in one sentence."
)

SCORE_PROMPT = """Report under review, for {company} ({quarter}):
---
{draft}
---

The evidence the report was written from. Nothing outside this list is
established fact, and a finding marked UNSOURCED is the writer's recollection
rather than something a source confirms:
{findings}

Sources the report may cite by index:
{sources}

Rubric:
{criteria}

{scale}

{anchors}

Score every criterion and give a one-sentence reason for each."""

COMPARE_PROMPT = """Two market research reports on {company} ({quarter}).

=== REPORT A ===
{a}

=== REPORT B ===
{b}

{evidence}

Rubric:
{criteria}

{scale}

Which report is better overall? Answer "A", "B", or "tie" if they are genuinely
equivalent. Judge on the rubric only -- not on which is longer."""


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=1, le=5)
    reason: str


class JudgeScore(BaseModel):
    """Absolute scores for one report."""

    scores: list[CriterionScore]
    overall: int = Field(ge=1, le=5, description="Holistic score, not an average")

    def by_criterion(self) -> dict[str, int]:
        return {s.criterion: s.score for s in self.scores}

    @property
    def mean(self) -> float:
        return round(sum(s.score for s in self.scores) / len(self.scores), 2) if self.scores else 0.0


class Verdict(BaseModel):
    """A pairwise comparison."""

    winner: Literal["A", "B", "tie"]
    reason: str


@dataclass
class Comparison:
    """One pairwise comparison, run in both orders to cancel position bias."""

    company: str
    forward: str = ""
    swapped: str = ""
    reason: str = ""
    error: str = ""
    grounding_judged: bool = False
    """Whether the judge saw each report's evidence. Without it, grounding is
    left out of the rubric rather than judged blind."""

    @property
    def winner(self) -> str:
        """Consistent across both orderings, or a tie.

        `forward` is judged with A first; `swapped` with the same reports in the
        opposite order, so its verdict is inverted before comparing.
        """
        if self.error:
            return "error"
        inverted = {"A": "B", "B": "A", "tie": "tie"}[self.swapped]
        return self.forward if self.forward == inverted else "tie"

    @property
    def order_dependent(self) -> bool:
        """True when the judge flipped -- a direct read on its position bias."""
        if self.error:
            return False
        return self.forward != {"A": "B", "B": "A", "tie": "tie"}[self.swapped]


def _criteria_block(grounding: bool = True) -> str:
    return "\n".join(f"- {name}: {desc}" for name, desc in CRITERIA.items()
                     if grounding or name != "grounding")


# Grounding asks whether claims trace to "a finding below"; a comparison shows
# two reports, so each needs its own evidence, labelled as its own.
_COMPARE_GROUNDING = (
    "- grounding: Every substantive claim is traceable to the evidence shown for "
    "that report, cited as [n]. A confident, fluent claim with no finding behind "
    "it is the WORST case, not a neutral one -- score it low however well it "
    "reads. Claims from UNSOURCED findings must be hedged."
)

_NO_EVIDENCE = (
    "Grounding is not judged in this comparison: the evidence these reports were "
    "written from was not kept, and judging whether claims are supported without "
    "seeing what supports them is how a fabricated report once scored 5/5. Judge "
    "the remaining criteria only."
)


def _evidence_block(name: str, evidence: dict) -> str:
    from ..agents.base import format_findings, format_sources
    from ..state import Finding, Source

    findings = [Finding(**f) for f in evidence.get("findings", [])]
    sources = [Source(**{k: v for k, v in s.items() if k != "content"})
               for s in evidence.get("sources", [])]
    return (f"=== EVIDENCE BEHIND REPORT {name} ===\n"
            f"Findings (UNSOURCED means the writer's recollection):\n{format_findings(findings)}\n"
            f"Sources it may cite by index:\n{format_sources(sources)}")


def score_report(deps: Deps, state) -> JudgeScore:
    """Absolute rubric scores for one report.

    The findings and sources go in alongside the draft. Without them the judge
    was asked whether claims were traceable to evidence while being shown no
    evidence -- so it scored how grounded the prose *sounded*, and rated a
    report with zero citations 5/5 on grounding, above a properly sourced one.
    """
    from ..agents.base import ask
    from ..agents.base import format_findings, format_sources

    return ask(
        deps.judge,
        JudgeScore,
        SYSTEM,
        SCORE_PROMPT.format(
            company=state.get("company", ""),
            quarter=state.get("quarter", ""),
            draft=_body(state.get("draft", "")),
            findings=format_findings(state.get("findings", []) or []),
            sources=format_sources(state.get("sources", []) or []),
            criteria=_criteria_block(),
            scale=SCALE,
            anchors=ANCHORS,
        ),
        meter=deps.meter("Judge"),
    )


def compare_reports(deps: Deps, company: str, quarter: str, a: str, b: str,
                    evidence_a: dict | None = None, evidence_b: dict | None = None) -> Comparison:
    """Compare two drafts in both orderings.

    Two calls rather than one, deliberately: a single ordering measures the
    judge's position bias as much as the reports.

    Each report is shown with the evidence it was written from, which travels
    with it when the order is swapped -- two runs research separately, so one
    report's findings say nothing about the other's. Without evidence for both,
    grounding leaves the rubric. This path once showed the judge the two drafts
    alone, the setup `score_report` was fixed for in September; it was missed
    because nothing had run it since.
    """
    from ..agents.base import ask

    grounded = bool(evidence_a and evidence_b)
    result = Comparison(company=company, grounding_judged=grounded)
    if grounded:
        criteria = "\n".join([_COMPARE_GROUNDING, _criteria_block(grounding=False)])
    else:
        criteria = _criteria_block(grounding=False)
    try:
        orders = (("forward", (a, evidence_a), (b, evidence_b)),
                  ("swapped", (b, evidence_b), (a, evidence_a)))
        for label, (first, first_ev), (second, second_ev) in orders:
            evidence = ("\n\n".join([_evidence_block("A", first_ev), _evidence_block("B", second_ev)])
                        if grounded else _NO_EVIDENCE)
            verdict = ask(
                deps.judge,
                Verdict,
                SYSTEM,
                COMPARE_PROMPT.format(
                    company=company, quarter=quarter, a=_body(first), b=_body(second),
                    evidence=evidence, criteria=criteria, scale=SCALE,
                ),
                meter=deps.meter("Judge"),
            )
            setattr(result, label, verdict.winner)
            if label == "forward":
                result.reason = verdict.reason
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        log.exception("comparison failed for %s", company)

    if result.order_dependent:
        log.warning("judge flipped when order was swapped for %s -- scored as tie", company)
    return result


@dataclass
class Agreement:
    """How often the judge matches a human label."""

    n: int = 0
    matches: int = 0
    disagreements: list[dict] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return round(self.matches / self.n, 3) if self.n else 0.0

    @property
    def verdict(self) -> str:
        """A judge below chance-adjusted usefulness should not be trusted."""
        if self.n < 10:
            return "insufficient labels to say"
        if self.rate >= 0.8:
            return "usable"
        if self.rate >= 0.6:
            return "weak — treat scores as directional only"
        return "unusable — do not report these scores"


def agreement(judge_labels: dict[str, str], human_labels: dict[str, str]) -> Agreement:
    """Compare judge verdicts to human ones over the same items.

    Only items a human actually labelled are scored, so a partial labelling set
    is fine -- the point is to know whether the judge tracks a person, before
    any of its numbers are quoted.
    """
    result = Agreement()
    for item, human in human_labels.items():
        if item not in judge_labels:
            continue
        result.n += 1
        if judge_labels[item] == human:
            result.matches += 1
        else:
            result.disagreements.append(
                {"item": item, "judge": judge_labels[item], "human": human}
            )
    return result


def rescore_drafts(deps: Deps, run: dict, on_score=None) -> dict:
    """Re-score a stored run's drafts with the current rubric.

    A rubric change should be testable without regenerating twelve reports:
    the drafts are already saved, and holding them fixed isolates the judge's
    behaviour from the pipeline's.

    The judge sees each draft's stored findings and sources, as `score_report`
    always intended. This path once passed the draft alone -- the very setup
    that had the judge score a fabricated report 5/5 on grounding -- and went
    unnoticed because no stored run kept its evidence until 2026-12-07. A run
    without evidence is still scored, but its grounding score is dropped and
    the row says why: a grounding score made blind is worse than none.
    """
    from ..state import Finding, Source

    stored = run.get("evidence") or {}
    scores: dict[str, dict] = {}
    for label, draft in (run.get("drafts") or {}).items():
        if not draft:
            continue
        company, _, quarter = label.partition(" ")
        found = stored.get(label)
        state = {"company": company, "quarter": quarter, "draft": draft}
        if found:
            state["findings"] = [Finding(**f) for f in found.get("findings", [])]
            state["sources"] = [Source(**s) for s in found.get("sources", [])]
        try:
            verdict = score_report(deps, state)
            scores[label] = {"overall": verdict.overall, **verdict.by_criterion()}
            if not found:
                scores[label].pop("grounding", None)
                scores[label]["no_evidence"] = True
        except Exception as exc:
            log.warning("rescore failed for %s: %s", label, exc)
            scores[label] = {"error": f"{type(exc).__name__}: {exc}"}
        if on_score:
            on_score(label, scores[label])
    return scores


def spread(scores: dict[str, dict], criterion: str) -> dict:
    """How much a criterion actually varies across reports.

    A criterion with one distinct value is not measuring anything, however
    confident its number looks.
    """
    values = [s[criterion] for s in scores.values() if criterion in s]
    if not values:
        return {"n": 0, "distinct": 0, "values": []}
    return {
        "n": len(values),
        "distinct": len(set(values)),
        "min": min(values),
        "max": max(values),
        "mean": round(sum(values) / len(values), 2),
        "values": sorted(values),
        "degenerate": len(set(values)) == 1,
    }
