"""Runs the eval suite and writes a comparable result file.

Results are written as JSON keyed by a run label so two runs can be diffed --
which is the point of the harness. A prompt change that raises the
sourced-finding rate but doubles unattributed figures is a regression, and only
a stored baseline makes that visible.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from ..agents.figures import CITATION_CHECK, FIGURE_CHECK, ungrounded_figures
from ..deps import Deps
from ..graph import run_report
from ..state import Finding, Source
from .cases import Case
from .metrics import Metrics, aggregate, score_run
from .seeded import run_probes, score_probes

log = logging.getLogger(__name__)


def run_case(
    deps: Deps, case: Case, max_revisions: int | None = None, judge: bool = False
) -> tuple[Metrics, str, dict]:
    """Run one report and score it. Failures become a scored row, not a crash.

    Returns the metrics, the draft, and the evidence the draft was written
    from. Drafts alone were stored before, which left every later measure
    unable to rescore old runs: `ungrounded_figure_count` needs the findings
    and sources a draft was checked against, and they were gone.
    """
    started = time.time()
    spent_before = deps.ledger.total().cost_usd
    try:
        state = run_report(
            deps,
            company=case.company,
            quarter=case.quarter,
            focus=case.focus,
            max_revisions=max_revisions,
        )
    except Exception as exc:
        log.exception("case %s failed", case.label)
        return Metrics(
            company=case.company,
            quarter=case.quarter,
            duration_s=round(time.time() - started, 1),
            error=f"{type(exc).__name__}: {exc}",
        ), "", {}

    metrics = score_run(state, duration_s=time.time() - started, revenue_usd=case.revenue_usd)
    metrics.extra["coverage"] = case.coverage
    # What this report cost, read off the shared ledger as a difference -- the
    # judge, when on, is counted in it too, since it is part of scoring the case.
    metrics.extra["cost_usd"] = round(deps.ledger.total().cost_usd - spent_before, 4)

    if judge:
        from .judge import score_report

        try:
            verdict = score_report(deps, state)
            metrics.extra["judge"] = {
                "overall": verdict.overall,
                "mean": verdict.mean,
                **verdict.by_criterion(),
            }
        except Exception as exc:
            # A judge failure must not invalidate a run's real metrics.
            log.warning("judge failed for %s: %s", case.label, exc)
            metrics.extra["judge_error"] = str(exc)

    return metrics, state.get("draft", ""), evidence_of(state)


def evidence_of(state) -> dict:
    """What a draft was written and checked against, in a form JSON can keep.

    Page excerpts are kept, though only research reads them. They were left
    out until 2026-12-08, and a review of an approved report that called a
    non-GAAP margin GAAP then could not tell whether the cited page said so
    or the model did: the text research was shown was gone.
    """
    return {
        "findings": [f.model_dump() for f in state.get("findings", []) or []],
        "sources": [
            {"title": s.title, "url": s.url, "snippet": s.snippet,
             **({"content": s.content} if getattr(s, "content", "") else {})}
            for s in state.get("sources", []) or []
        ],
        "revenue_finding": state.get("revenue_finding"),
        "coverage_gaps": list(state.get("coverage_gaps") or []),
        "research_stats": dict(state.get("research_stats") or {}),
    }


def run_suite(
    deps: Deps,
    cases: list[Case],
    max_revisions: int | None = None,
    with_probes: bool = True,
    judge: bool = False,
    on_case: Callable[[Case, Metrics], None] | None = None,
) -> dict:
    """Run every case plus the seeded-error probes; return the full result."""
    started = time.time()
    runs: list[Metrics] = []

    drafts: dict[str, str] = {}
    evidence: dict[str, dict] = {}
    for case in cases:
        metrics, draft, found = run_case(deps, case, max_revisions=max_revisions, judge=judge)
        runs.append(metrics)
        drafts[case.label] = draft
        evidence[case.label] = found
        if on_case:
            on_case(case, metrics)

    result = {
        "label": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model": deps.settings.model,
        "reviewer_model": deps.settings.reviewer_model,
        "provider": deps.settings.provider,
        # Recorded because it changes what every number means: 1 scores first
        # drafts with no chance to revise, 2 scores what the CLI and web ship.
        "max_revisions": max_revisions if max_revisions is not None else deps.settings.max_revisions,
        "figure_check": FIGURE_CHECK,
        "citation_check": CITATION_CHECK,
        "cases": [m.to_dict() for m in runs],
        "summary": aggregate(runs),
        "by_coverage": _by_coverage(runs),
        "total_duration_s": round(time.time() - started, 1),
        # The whole run, probes included once they finish -- see below.
        "cost": {},
        "drafts": drafts,
        "evidence": evidence,
    }

    if judge:
        result["judge_summary"] = _judge_summary(runs)

    if with_probes:
        probes = run_probes(deps)
        result["probes"] = [asdict(p) for p in probes]
        result["probe_summary"] = score_probes(probes)

    total = deps.ledger.total()
    result["cost"] = {
        "usd": round(total.cost_usd, 4),
        "calls": total.calls,
        "input_tokens": total.input_tokens,
        "output_tokens": total.output_tokens,
        "priced": total.priced,
        "by_agent": {a: round(s.cost_usd, 4) for a, s in deps.ledger.by_agent().items()},
    }
    return result


def _judge_summary(runs: list[Metrics]) -> dict:
    """Average rubric scores across runs the judge actually scored."""
    scored = [m.extra["judge"] for m in runs if "judge" in m.extra]
    if not scored:
        return {"scored": 0}

    keys = [k for k in scored[0] if k != "mean"]
    return {
        "scored": len(scored),
        "failed": sum(1 for m in runs if "judge_error" in m.extra),
        **{k: round(sum(s[k] for s in scored) / len(scored), 2) for k in keys},
    }


def _by_coverage(runs: list[Metrics]) -> dict:
    """Break the headline metric out by expected evidence availability.

    The aggregate alone hides the interesting result: whether thin coverage
    produces honest hedging or confident invention.
    """
    groups: dict[str, list[Metrics]] = {}
    for m in runs:
        if not m.error:
            groups.setdefault(m.extra.get("coverage", "unknown"), []).append(m)

    return {
        coverage: {
            "cases": len(ms),
            "sourced_finding_rate": round(sum(m.sourced_finding_rate for m in ms) / len(ms), 3),
            "unattributed_figure_count": round(
                sum(m.unattributed_figure_count for m in ms) / len(ms), 2
            ),
            "ungrounded_figure_count": round(
                sum(m.ungrounded_figure_count for m in ms) / len(ms), 2
            ),
            "citation_count": round(sum(m.citation_count for m in ms) / len(ms), 1),
        }
        for coverage, ms in sorted(groups.items())
    }


def save(result: dict, directory: Path) -> Path:
    """Write the result to `<directory>/<label>.json` and return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"eval-{result['label']}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def load_baseline(directory: Path, like: dict | None = None) -> dict | None:
    """The most recent stored result, or None if this is the first run.

    With `like`, prefer the newest run covering the same companies -- otherwise
    a smoke run silently becomes the baseline for a full-suite run.
    """
    files = sorted(directory.glob("eval-*.json"))
    if not files:
        return None

    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if like is not None:
        wanted = {c.label for c in like} if hasattr(like, "__iter__") else set()
        for run in reversed(runs):
            if _labels(run) == wanted:
                return run
    return runs[-1]


def _labels(run: dict) -> set[str]:
    """The questions a run asked: company *and* period, since 2026-12-07 when
    the offset-fiscal cases moved from "Q4 2025" to "Q4 FY2025"."""
    return {f"{c['company']} {c.get('quarter', '')}".strip() for c in run.get("cases", [])}


def comparable(current: dict, baseline: dict | None) -> str:
    """Explain why two runs cannot be diffed, or "" if they can.

    A 2-case smoke run and a 12-case full run produce summary figures over
    different companies, so a delta between them measures the case list rather
    than any change to the pipeline.
    """
    if not baseline:
        return ""

    now, was = _labels(current), _labels(baseline)
    if now != was:
        if len(now) == len(was):
            return (
                f"baseline asked about {', '.join(sorted(was - now))}; this run about "
                f"{', '.join(sorted(now - was))} — a different question, not a better answer"
            )
        return (
            f"baseline covered {len(was)} case(s), this run {len(now)} — "
            "the delta would reflect the case list, not the pipeline"
        )
    if current.get("model") != baseline.get("model"):
        return (
            f"baseline used {baseline.get('model')}, this run "
            f"{current.get('model')} — the delta includes the model change"
        )
    now_drafts, was_drafts = current.get("max_revisions"), _drafts_reviewed(baseline)
    if now_drafts is not None and was_drafts is not None and now_drafts != was_drafts:
        return (
            f"baseline reviewed each report up to {was_drafts} time(s), this run up to "
            f"{now_drafts} — a revision round changes every number, so the delta "
            "would partly measure the setting"
        )
    if current.get("reviewer_model") != baseline.get("reviewer_model"):
        # Not a reason to refuse the diff -- comparing reviewers can be the
        # point -- but open issues and approval are raised *by* the reviewer,
        # so a new one changes the ruler as well as the thing measured.
        return (
            f"baseline was reviewed by {baseline.get('reviewer_model')}, this run by "
            f"{current.get('reviewer_model')} — open issues and approval come from a "
            "different reviewer; read ungrounded_figure_count, which no model sets"
        )
    return ""


def _drafts_reviewed(run: dict) -> int | None:
    """A run's revision setting -- recorded, or for older runs, inferred.

    Results before 2026-12-07 did not record it. Every one of them ran at 1,
    and their `revisions_used` shows it; the highest value seen is a lower
    bound on the setting, which is all an old file can say.
    """
    if run.get("max_revisions") is not None:
        return run["max_revisions"]
    used = [c.get("revisions_used") for c in run.get("cases", []) if c.get("revisions_used")]
    return max(used) if used else None


def rescored_ungrounded(run: dict) -> float | None:
    """A stored run's mean ungrounded-figure count under the current rule.

    Possible only for runs that kept their evidence (2026-12-07 onwards);
    None for older ones, whose count cannot be redone.
    """
    drafts, evidence = run.get("drafts") or {}, run.get("evidence") or {}
    counts = []
    for case in run.get("cases", []):
        if case.get("error"):
            continue
        label = f"{case['company']} {case['quarter']}"
        if label not in drafts or label not in evidence:
            return None
        found = evidence[label]
        counts.append(len(ungrounded_figures(
            drafts[label],
            [Finding(**f) for f in found.get("findings", [])],
            [Source(**s) for s in found.get("sources", [])],
        )))
    return round(sum(counts) / len(counts), 3) if counts else None


def compare(current: dict, baseline: dict | None) -> list[dict]:
    """Diff headline metrics against a baseline.

    `better` encodes direction per metric, because a rise is an improvement for
    citations and a regression for unattributed figures.

    A baseline whose ungrounded figures were counted by an older rule is
    recounted from its stored drafts and evidence, so a change of rule never
    shows up as a change in the reports. Where it cannot be recounted, the
    row is left out rather than compared.
    """
    if not baseline:
        return []

    if baseline.get("citation_check", 0) != current.get("citation_check", 0):
        # Before the check every cited finding counted as sourced, and the old
        # runs kept no page text to redo it against: not comparable, not shown.
        baseline = {**baseline, "summary": {
            k: v for k, v in baseline["summary"].items() if k != "sourced_finding_rate"}}

    if baseline.get("figure_check", 1) != current.get("figure_check", 1):
        recount = rescored_ungrounded(baseline)
        summary = {k: v for k, v in baseline["summary"].items() if k != "ungrounded_figure_count"}
        if recount is not None:
            summary["ungrounded_figure_count"] = recount
        baseline = {**baseline, "summary": summary}

    higher_is_better = {
        "sourced_finding_rate": True,
        "cited_section_rate": True,
        "citation_count": True,
        "approval_rate": True,
        "unattributed_figure_count": False,
        "ungrounded_figure_count": False,
        "coverage_gap_count": False,
        "revenue_correct_rate": True,
        "searches_empty": False,
        "orphan_citation_count": False,
        "revisions_used": False,
    }

    rows = []
    for metric, higher in higher_is_better.items():
        now = current["summary"].get(metric, 0)
        if metric in ("ungrounded_figure_count", "sourced_finding_rate") and metric not in baseline["summary"]:
            continue  # counted by an older rule and not recountable
        was = baseline["summary"].get(metric, 0)
        if now is None or was is None:  # a rate nothing was checked against
            continue
        delta = round(now - was, 3)
        rows.append(
            {
                "metric": metric,
                "baseline": was,
                "current": now,
                "delta": delta,
                "improved": None if delta == 0 else ((delta > 0) == higher),
            }
        )
    return rows
