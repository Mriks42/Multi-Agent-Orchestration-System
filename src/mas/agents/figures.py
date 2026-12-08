"""Mechanical check that every material figure in the draft came from the evidence.

The writer's remaining failure mode is invented numbers: a live Shopify run with
13 sourced findings and 22 sources produced "GMV increased by 38%", a figure no
finding contained. The Reviewer is asked to catch exactly that and does not do it
reliably -- the same reason `check_citations` exists. Anything code can settle
exactly should not be delegated to a model that settles it sometimes.

Scope is deliberately narrow: only *material* figures are checked -- currency
amounts, percentages, and magnitudes. Those carry the factual weight and are
what gets invented. Bare counts ("three segments"), years and quarter labels are
skipped, because flagging them buys nothing and every false positive costs the
writer a revision it could have spent on a real defect.

Two false-positive classes shaped the design:

* **Format mismatch** -- "$11.6 billion" in the draft against "$11.63B" in a
  finding. Solved: figures are parsed to a number and compared with a tolerance
  taken from the written precision, so rounding matches and invention does not.
* **Derived figures** -- "up 31%", computed from two findings that each give a
  level but not the delta. A figure that matches no evidence is accepted when
  it is simple arithmetic on grounded figures the reader can see beside it,
  and the text says it is a calculation (see `_derived_in`). What remains is
  still raised as "major" rather than "blocker", because arithmetic the check
  does not recognise exists. This check reduces fabrication; it does not end it.

The haystack is the findings *and* the sources, because the Writer is shown
both. A figure quoted from a source snippet is properly grounded even when no
finding distilled it, and flagging it would be a false positive. Whether a
grounded figure is *attributed* is a separate question, handled by the prompt's
UNSOURCED rules and measured by `unattributed_figure_count`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..state import Issue
from .base import report_body, split_sections

# Multipliers for magnitude suffixes. Single letters are allowed because drafts
# use them ("$11.6B"), and are safe only with the trailing \b in _FIGURE below:
# without it the "b" in "5 bank branches" would read as five billion.
_MAGNITUDES = {
    "trillion": 1e12, "tn": 1e12, "t": 1e12,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "million": 1e6, "mm": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
}

_FIGURE = re.compile(
    r"""
    (?P<currency>[$€£])?\s*
    (?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    \s*
    (?P<magnitude>trillion|billion|million|thousand|bn|tn|mm|[btmk])?\b
    \s*
    (?P<percent>%|percentage\s+points?|percent|bps|basis\s+points?|points?)?
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Citation markers are stripped before parsing: "[12]" is an index into the
# source list, not a quantity, and reads as one to any number-matching regex.
_CITATION = re.compile(r"\[\d+\]")

# Which rule `ungrounded_figures` applies, recorded with every eval result so a
# comparison never sets counts made by different rules against each other.
# 1: any figure absent from the evidence. 2 (2026-12-07): shown arithmetic on
# grounded figures is accepted as derived.
FIGURE_CHECK = 2

# Whether research checked that cited sources state each finding (agents/support.py).
# 0 before 2026-12-08: every cited finding counted as sourced.
CITATION_CHECK = 1

# How many distinct ungrounded figures to report. A draft full of invented
# numbers needs a rewrite, not forty issues; the message says how many remain.
_MAX_ISSUES = 6


@dataclass(frozen=True)
class Figure:
    """One parsed figure: what it means, not how it was written.

    `tolerance` is half the last significant digit as written, which is what
    makes rounding legitimate -- "$11.6B" tolerates anything that rounds to it,
    while "$11.63B" demands the tighter number the extra digit claims.
    """

    kind: str  # "percent" or "quantity" -- 38% must never match 38 million
    value: float
    tolerance: float
    text: str  # as it appears, so the issue can quote the draft

    def matches(self, other: "Figure") -> bool:
        """True when the two could be the same number written to either precision."""
        if self.kind != other.kind:
            return False
        allowed = max(self.tolerance, other.tolerance) + 1e-9
        return abs(self.value - other.value) <= allowed

    @property
    def currency(self) -> bool:
        """Written as money. Dollars are never added to customer counts."""
        return self.text[:1] in "$€£"


_body = report_body  # the same stripping every reader of a draft needs


def extract_figures(text: str) -> list[Figure]:
    """Parse every material figure in `text`.

    Material means the number carries a unit that makes it a claim: a currency
    symbol, a percentage, a magnitude word, or a thousands separator. A bare
    integer is skipped, which is what keeps years ("2025"), quarter labels
    ("Q1") and counts ("3 segments") out of the check.
    """
    return [figure for _, _, figure in _figure_spans(text)]


def _figure_spans(text: str) -> list[tuple[int, int, Figure]]:
    """Every material figure with where it sits in `text`.

    Citations are blanked to equal length rather than removed, so positions
    in the scanned text are positions in `text`.
    """
    figures = []
    blanked = _CITATION.sub(lambda m: " " * len(m.group()), text)
    for m in _FIGURE.finditer(blanked):
        number, magnitude, percent = m.group("number"), m.group("magnitude"), m.group("percent")

        if not (m.group("currency") or percent or magnitude or "," in number):
            continue

        multiplier = _MAGNITUDES[magnitude.lower()] if magnitude else 1.0
        kind = "quantity"
        if percent and percent.lower().startswith("point") and float(number.replace(",", "")) >= 100:
            # "2026 points to slower growth" is a verb, not a 2,026-point change.
            continue
        if percent:
            kind = "percent"
            # 100 bps is 1%, so basis points are percent scaled by a hundredth.
            # Rescaling rather than adding a third kind lets a draft's "100 bps"
            # match a finding's "1%", which is the same fact either way.
            if percent.lower().startswith(("bps", "basis")):
                multiplier = 0.01

        decimals = len(number.partition(".")[2])
        unit = multiplier * (10.0 ** -decimals)
        written = m.group(0).strip()
        start = m.start() + m.group(0).index(written)
        figures.append((start, start + len(written), Figure(
            kind=kind,
            value=float(number.replace(",", "")) * multiplier,
            tolerance=unit / 2,
            text=written,
        )))
    return figures


def _evidence_text(findings, sources) -> str:
    """Everything the Writer was shown that could legitimately carry a figure."""
    parts = [f.claim for f in findings]
    parts += [f"{s.title} {s.snippet}" for s in sources]
    return "\n".join(parts)


# ------------------------------------------------------------------ derivations
#
# Every false positive in the first full Claude eval (36 of 36 flags, 2026-12-07)
# was correct arithmetic: "$9.4 billion ÷ $27.2 billion ≈ 34.6%", "$341 million
# from $461 million, a $120 million decline". The check told the writer to show
# its working and then could not recognise working once shown -- an objection no
# revision can answer, which is how a revision loop treadmills.
#
# The danger in accepting arithmetic is coincidence. A paragraph with eight
# grounded numbers offers hundreds of sums and ratios, and an invented integer
# percentage will often land on one. Three things keep that down: operands must
# themselves be grounded (or already derived), they must be close, and the wider
# the search the more the text must say it is a calculation.

# Text that says a figure was computed. Required for the full set of operations.
# The minus sign counts only as "−" (U+2212): a hyphen between numbers is
# far more often a range ("$4.06-$4.10 billion") than a subtraction.
# Not "less", "plus" or "equal to": "less than", "plus or minus 2%" and "equal
# to 68% of GMV" are how sources are quoted, not how arithmetic is shown.
_DERIVATION = re.compile(
    r"÷|×|≈|\d\s*/\s*[$€£]?\d|[\d%]\s*[−+]\s*[$€£]?\d|\bdivid\w*|\bminus\b|\bsubtract\w*|\bdifference\b"
    r"|\bgap between\b|\bmidpoint\b|\baverage\b|\bour (?:own )?(?:calculation|arithmetic)\b"
    r"|\bcalculat\w*|\bcomput\w*|\bapplying\b|\bimpl(?:y|ies|ied)\b|\bequals\b|\bgives?\b"
    r"|\bsum\b|\badding\b|\bmultipl\w*",
    re.IGNORECASE,
)

# A sentence that is about the one before it: "This is our calculation: ...".
# Only such a sentence lends its calculation words to the previous one;
# otherwise any figure followed by a sentence with a "÷" in it would qualify.
_BACK_REFERENCE = re.compile(
    r"^\W*(?:this|that|these|those|our|we|calculated|computed|based on)\b", re.IGNORECASE)

# Text that names a midpoint; without it, the middle of two figures is not offered.
_MIDPOINT = re.compile(r"\bmid-?points?\b|\baverage\b|\bmiddle\b", re.IGNORECASE)

# A percentage written as a change in points. Adding two percentages means
# something only when one of them is a change: 70.6% plus 50 basis points.
_POINTS = re.compile(r"points?\b|bps", re.IGNORECASE)

# Text that frames a figure as a change. Enough on its own only for a change
# between two figures in the same or the previous sentence: "32,700 customers,
# up from 30,000: 2,700 more, or roughly 9% growth".
_COMPARISON = re.compile(
    r"\b(?:up|down|ros[ei]n?|rise|fell|fall(?:en|ing)?|declin\w*|grew|grow\w*|increas\w*"
    r"|decreas\w*|higher|lower|more|fewer|less|gain\w*|beat|gap|chang\w*|widen\w*"
    r"|narrow\w*|expan\w*|contract\w*|improv\w*|drop\w*|shr[aiu]nk\w*)\b",
    re.IGNORECASE,
)

# How far an operand may sit from the figure, in sentences. Before: a
# calculation usually restates figures given a sentence or three earlier. After:
# "...was 13.4% of revenue. This is our calculation: $21.56 million divided by..."
_BEFORE, _AFTER = 3, 1
# One operand must sit this close: the calculation's own sentence, the one it
# restates, or the one that follows it with the working.
_OWN = 1

# A derived figure written to this many significant digits vouches for its
# restatements in other sections; a rounder one only within its own.
_CARRY_DIGITS = 3
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

# Splits at sentence ends and at line breaks, which end bullets and headings.
# A decimal point is followed by a digit, not a space, so it never splits.
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

# An operator written between two figures: "$35.6 billion ÷ $39.3 billion",
# "the $21.56 million operating loss divided by revenue of $160.40 million".
# "less than" and "plus or minus" are not arithmetic, and a hyphen is a range.
_OPERATOR = re.compile(
    r"÷|/|×|−|\+|\bdivided by\b|\bminus\b|\bless\b(?!\s+than)|\bplus\b(?!\s+or\b)|\btimes\b",
    re.IGNORECASE,
)
_OPERATION = {"÷": "div", "/": "div", "divided by": "div", "×": "mul", "times": "mul",
              "−": "sub", "minus": "sub", "less": "sub", "+": "add", "plus": "add"}
# Subtracting a negative, written out: "$8.0 million − (−$21.56 million)". The
# parser reads figures unsigned, so this is the addition it amounts to.
_MINUS_NEGATIVE = re.compile(r"[−-]\s*\(\s*[−-]\s*$")

# A figure divided by a bare whole number -- a count of quarters, of months.
_BY_COUNT = re.compile(r"\s*(?:÷|/|divided by)\s*(\d{1,2})\b(?![.,]\d|\s*%)", re.IGNORECASE)

# A sum divided by its count, written after the last term: "...) ÷ 2".
_HALVED = re.compile(r"\s*\)?\s*(?:÷|/|divided by)\s*2\b", re.IGNORECASE)

# Words allowed between two figures for the operator to join them -- room for
# "operating loss [4] divided by Q4 revenue of", not for a separate clause.
_JOIN_WORDS = 8

# A currency amount written without its magnitude: "$43.0" for "$43.0 billion".
_SHORTHAND = re.compile(r"[$€£]\s*[\d,]+(?:\.\d+)?")


def _changes(a: Figure, b: Figure) -> list[tuple[str, float]]:
    """Difference and growth: the operations a comparison sentence performs."""
    if a.kind != b.kind or a.currency != b.currency:
        return []
    results = [(a.kind, abs(a.value - b.value))]
    if a.kind == "quantity" and a.value > 0 and b.value > 0:
        results.append(("percent", abs(a.value / b.value - 1) * 100))
    return results


def _arithmetic(a: Figure, b: Figure, midpoint: bool = False) -> list[tuple[str, float]]:
    """Every simple operation on an ordered pair of figures.

    A midpoint only when the text names one: the middle of 18% and 26% is 22%,
    and so, by coincidence, was a wrong figure planted in a sentence about a
    different range.
    """
    results = _changes(a, b)
    if a.kind == b.kind and a.currency == b.currency:
        if midpoint:
            results.append((a.kind, (a.value + b.value) / 2))
        if a.kind == "quantity" or _POINTS.search(a.text + " " + b.text):
            results.append((a.kind, a.value + b.value))
        if a.kind == "quantity" and a.value > 0 and b.value > 0:
            results.append(("percent", a.value / b.value * 100))
    if a.kind == "quantity" and b.kind == "percent" and b.value > 0 and not _POINTS.search(b.text):
        # A percentage applied to an amount: a share of it, a band around it,
        # or the base it grew from ("$84 billion, up 38%" -> $60.9 billion).
        # Never a change in points: "$951 million / (1 + 10 points)" is no rate.
        p = b.value / 100
        results += [("quantity", a.value * p), ("quantity", a.value * (1 + p)),
                    ("quantity", a.value * (1 - p)), ("quantity", a.value / (1 + p))]
    return results


def _produces(figure: Figure, operands: list[Figure], operation, anchors=None) -> bool:
    """True when some operation on two of the operands, as written, gives the figure.

    `anchors` are the indexes of operands that sit in the figure's own
    calculation; when given, every pair must use one. A figure equal to
    another is never paired with it: a number divided by its own restatement
    "derives" 100%.

    As written, with no allowance for the operands' own rounding: a writer
    computes from the numbers on the page, and every correct derivation in the
    eval reproduced from them exactly. Allowing for operand precision was tried
    and let in coincidences -- "$1 million" spans half a million either way,
    so its ratio to $100,000 "matched" anything from 7% to 13%. The comparison
    is strict for the same reason: 12.5, the midpoint of 11% and 14%, is not
    evidence for a writer's 13%.
    """
    for i, a in enumerate(operands):
        for j, b in enumerate(operands):
            if i == j or a.matches(b):
                continue
            if anchors is not None and i not in anchors and j not in anchors:
                continue
            for kind, value in operation(a, b):
                if kind == figure.kind and _close(value, figure):
                    return True
    return False


def _close(value: float, figure: Figure, inclusive: bool = False) -> bool:
    """Whether a computed value is what the figure, as written, states.

    To the figure's own precision -- and, for a whole number ending in zeros,
    to the rounding those zeros imply, capped at half a percent: 32,700 less
    4,310 is 28,390, which a writer gives as "about 28,400". The cap keeps
    "30,000" from absorbing everything between 25,000 and 35,000.
    """
    allowed = figure.tolerance
    number = _NUMBER.search(figure.text).group(0).replace(",", "")
    if "." not in number and number.rstrip("0") != number and float(number) > 0:
        zeros = len(number) - len(number.rstrip("0"))
        scale = figure.value / float(number)  # the magnitude the number was written in
        allowed = max(allowed, min(0.5 * 10 ** zeros * scale, figure.value * 0.005))
    gap = abs(value - figure.value)
    return gap <= allowed + 1e-9 if inclusive else gap < allowed


def _written(sentence: str, spans: list[tuple[int, int, int, Figure]]):
    """Calculations written out in a sentence, as (operand ids, results).

    `spans` are the sentence's figures in order, as (start, end, id, figure).
    Adjacent figures joined by one operator form a calculation; a run of
    additions is one sum, which is how "$2.5B + $0.57B + $0.511B ≈ $3.6B"
    becomes checkable at all. A division yields both readings a writer
    means by it: the ratio (13% of customers) and the change (a 19% rise).
    """
    links = []
    for (_, end, a, fa), (start, _, b, fb) in zip(spans, spans[1:]):
        between = sentence[end:start]
        negated = _MINUS_NEGATIVE.search(between)
        if negated:
            between = between[:negated.start()] + " + "
        ops = _OPERATOR.findall(between)
        if fa.matches(fb):
            continue  # "$39.3 billion ÷ $39.3 billion" proves nothing but a restatement
        if len(ops) == 1 and ";" not in between and len(re.findall(r"[A-Za-z]+", between)) <= _JOIN_WORDS:
            links.append((a, fa, _OPERATION[ops[0].lower()], b, fb))

    calculations = []
    chain: list[tuple[int, Figure]] = []
    for a, fa, op, b, fb in links + [(None, None, None, None, None)]:
        if op == "add" and (chain and chain[-1][0] == a):
            chain.append((b, fb))
            continue
        if len(chain) > 1:  # close the run of additions
            ids, figures = zip(*chain)
            if len({(f.kind, f.currency) for f in figures}) == 1:
                total = sum(f.value for f in figures)
                results = [(figures[0].kind, total)]
                # "(($951M + $961M) ÷ 2)": the sum halved is the midpoint asked for.
                last = next(end for _, end, j, _ in spans if j == ids[-1])
                if len(figures) == 2 and _HALVED.match(sentence, last):
                    results.append((figures[0].kind, total / 2))
                calculations.append((ids, results))
        chain = [(a, fa), (b, fb)] if op == "add" else []
        if op is None or op == "add":
            continue
        results = []
        same = fa.kind == fb.kind and fa.currency == fb.currency
        if op == "sub" and same:
            results = [(fa.kind, abs(fa.value - fb.value))]
        elif op == "div" and same and fa.kind == "quantity" and fb.value > 0:
            ratio = fa.value / fb.value
            results = [("percent", ratio * 100), ("percent", abs(ratio - 1) * 100)]
        elif op == "mul" and {fa.kind, fb.kind} == {"quantity", "percent"}:
            amount, share = (fa, fb) if fa.kind == "quantity" else (fb, fa)
            results = [("quantity", amount.value * share.value / 100)]
        if results:
            calculations.append(((a, b), results))

    # A figure divided by a plain count: "($4.6B ÷ 4)" for an average quarter.
    for start, end, a, fa in spans:
        count = _BY_COUNT.match(sentence, end)
        if count and fa.kind == "quantity":
            calculations.append(((a,), [("quantity", fa.value / int(count.group(1)))]))
    return calculations


def _restates(figure: Figure, operands: list[Figure]) -> bool:
    """"$43.0" right after "$43.0 billion" is the same figure, abbreviated."""
    if not _SHORTHAND.fullmatch(figure.text):
        return False
    return any(
        o.text.startswith(figure.text) and o.text[len(figure.text):][:1].isspace()
        for o in operands
    )


def _derived_in(text: str, evidence: list[Figure]) -> list[Figure]:
    """Figures in one section that are arithmetic on grounded figures beside them.

    Runs to a fixed point, so a figure derived from a derived figure counts --
    "$84 billion / 1.38 gives $60.9 billion. Dividing that by $94.46 billion
    gives about 64%" -- while a figure derived from an invented one never does:
    nothing ungrounded is ever an operand.
    """
    sentences = [s for s in (p.strip() for p in _SENTENCE.split(text)) if s]
    found: list[tuple[int, Figure]] = []
    written = []
    for i, sentence in enumerate(sentences):
        spans = []
        for start, end, figure in _figure_spans(sentence):
            spans.append((start, end, len(found), figure))
            found.append((i, figure))
        written.append(_written(sentence, spans))
    known = [any(f.matches(e) for e in evidence) for _, f in found]
    derived: list[Figure] = []
    # "about 10% (100% less 90%)": the whole needs no source -- but only as
    # working. A bare "grew 100%" is a claim like any other.
    for calculations in written:
        for ids, _ in calculations:
            for j in ids:
                figure = found[j][1]
                if figure.kind == "percent" and figure.value == 100 and not known[j]:
                    known[j] = True
                    derived.append(figure)

    def operands(k: int, before: int, after: int) -> list[tuple[int, Figure]]:
        i = found[k][0]
        return [(at, f) for j, (at, f) in enumerate(found)
                if j != k and known[j] and i - before <= at <= i + after]

    def derivable(k: int) -> bool:
        i, figure = found[k]
        near = operands(k, _BEFORE, _AFTER)
        figures = [f for _, f in near]
        if _restates(figure, figures):
            return True
        # A copy, to the same precision, of a figure already known in this
        # section: "That is $0.04 above consensus ($0.04 ÷ $0.55)".
        if any(j != k and known[j] and _same(figure, f) for j, (_, f) in enumerate(found)):
            return True
        # When the sentence writes the working out, the figure must be its
        # result -- not whatever other pair nearby happens to fit. Searching
        # for any fit is what let "about 16% of the customer count (4,310 ÷
        # 32,700 ≈ 13%)" through: 4,310 ÷ 3,610 from the sentence before is 16%.
        shown = [(ids, results) for ids, results in written[i]
                 if k not in ids and any(kind == figure.kind for kind, _ in results)]
        if shown:
            # Inclusive at the rounding boundary: with the working pinned beside
            # it there is no coincidence to guard against, and "about 11%
            # ($529M ÷ $4.6B)" is exactly 11.5%, rounded down.
            return any(
                all(known[j] for j in ids)
                and any(kind == figure.kind and _close(value, figure, inclusive=True)
                        for kind, value in results)
                for ids, results in shown
            )
        # An input to written working is a premise, not a result: it must be
        # sourced, a copy of something known, or at most a plain difference of
        # figures beside it -- "about 9% (2,700 ÷ 30,000)" after "32,700, up
        # from 30,000". The full search is what let a wrong "$3.04B ÷ $3.43B"
        # through, because $4.06B less 25% happens to be $3.04B.
        if any(k in ids for ids, _ in written[i]):
            return _produces(figure, [f for _, f in operands(k, 1, 0)], _changes)
        says = _DERIVATION.search(sentences[i]) or (
            i + 1 < len(sentences) and _BACK_REFERENCE.search(sentences[i + 1])
            and _DERIVATION.search(sentences[i + 1]))
        # The wider window holds only the second operand. One must sit in the
        # calculation itself -- this sentence or the one either side -- or
        # every pair in five sentences becomes a candidate, and coincidences
        # follow: requiring it cut wrong results let through from 24% to 7%.
        own = {n for n, (at, _) in enumerate(near) if i - _OWN <= at <= i + 1}
        named = bool(_MIDPOINT.search(sentences[i]))
        if says and _produces(figure, figures, lambda a, b: _arithmetic(a, b, named), own):
            return True
        # Without words saying "calculation", accept only a change between two
        # figures right beside it: few candidates, so few coincidences.
        return bool(_COMPARISON.search(sentences[i])) and _produces(
            figure, [f for _, f in operands(k, 1, 0)], _changes)

    changed = True
    while changed:
        changed = False
        for k in range(len(found)):
            if not known[k] and derivable(k):
                known[k] = changed = True
                derived.append(found[k][1])
    return derived


def _same(a: Figure, b: Figure) -> bool:
    """The same figure written to the same precision: a restatement, not a rounding.

    "70%" is not a restatement of a derived "70.1%" -- it is the precision at
    which a wrong number most often lands on a right one.
    """
    return a.kind == b.kind and a.tolerance == b.tolerance and abs(a.value - b.value) < a.tolerance


def _precise(figure: Figure) -> bool:
    """Written finely enough that meeting it again by chance is unlikely.

    Three significant digits: "$42.1 billion", "71.1%" and "12.3%" are; "9%"
    and "88%" are not. Relative precision was tried first and called "88%"
    precise -- half a point on 88 is small -- which let a derived 88% vouch
    for a wrong 87.6% two sections away.
    """
    digits = re.sub(r"\D", "", _NUMBER.search(figure.text).group(0)).lstrip("0")
    return len(digits) >= _CARRY_DIGITS


def _by_section(draft: str, findings, sources):
    """Each section's unshown figures, and every figure shown as derived.

    A derived figure covers its restatements in the section that derives it --
    a closing bullet repeats "the roughly 19% rate" calculated four lines up
    -- and, if precise, in every section: an outlook repeats a result, not
    its working. A round one does not travel between sections, because a
    report carries several small round percentages and one derived "9%"
    must not vouch for every other.
    """
    evidence = extract_figures(_evidence_text(findings, sources))
    sections = [(heading, text, _derived_in(text, evidence))
                for heading, text in split_sections(draft)]
    derived: list[Figure] = []
    for _, _, here in sections:
        derived += [f for f in here if not any(f.matches(d) for d in derived)]
    carried = [d for d in derived if _precise(d)]

    unshown: list[tuple[str, list[Figure]]] = []
    for heading, text, here in sections:
        missing = [
            figure for figure in extract_figures(text)
            if not any(figure.matches(known) for known in evidence)
            and not any(_same(figure, d) for d in here)
            and not any(_same(figure, c) for c in carried)
        ]
        unshown.append((heading, missing))
    return unshown, derived


def audit_figures(draft: str, findings, sources) -> tuple[list[Figure], list[Figure]]:
    """(ungrounded, derived): distinct material figures the evidence does not contain.

    Distinct by meaning, not spelling: a figure repeated in three sections is
    one defect.
    """
    unshown, derived = _by_section(draft, findings, sources)
    return _distinct(unshown), derived


def _distinct(unshown) -> list[Figure]:
    """The unshown figures across all sections, each meaning once."""
    distinct: list[Figure] = []
    for _, missing in unshown:
        for figure in missing:
            if not any(figure.matches(d) for d in distinct):
                distinct.append(figure)
    return distinct


def ungrounded_figures(draft: str, findings, sources) -> list[Figure]:
    """Distinct material figures in the draft neither in the evidence nor derived from it.

    Shared by the Reviewer's check and the eval metric, so the number a run is
    scored on is exactly the number the Reviewer was shown.
    """
    return audit_figures(draft, findings, sources)[0]


def check_figures(draft: str, findings, sources) -> list[Issue]:
    """Flag material figures in the draft that appear nowhere in the evidence.

    Deliberately not a blocker: derived figures are legitimate and cannot be
    matched, so a blocker here would stall reports on correct arithmetic. The
    fix offers the writer all three honest routes out.

    Each issue names the section the figure sits in. These issues were once
    section-less, and the Writer reads a section-less issue as report-wide --
    so one invented "13%" sent all seven sections back for a rewrite, six of
    them told to fix a figure they did not contain. Every needless rewrite is
    a fresh chance to invent something new, which is how the revision loop
    treadmills. A figure repeated in two sections is raised in both, because
    each section's writer has to change its own copy.
    """
    unshown, _ = _by_section(draft, findings, sources)
    ungrounded = _distinct(unshown)
    if not ungrounded:
        return []
    shown, overflow = ungrounded[:_MAX_ISSUES], ungrounded[_MAX_ISSUES:]

    issues: list[Issue] = []
    # Only where the figure is unshown. A section that shows the working for
    # the same number must not be told to: a live Datadog run raised "19%" in
    # three sections that each wrote "(4,310 ÷ 3,610 ≈ 1.19)", because the
    # issue went to every section containing the number, not to the one bullet
    # that restated it bare -- an objection the writer cannot answer.
    for heading, here in unshown:
        for figure in shown:
            if any(figure.matches(f) for f in here):
                issues.append(Issue(
                    severity="major",
                    section=heading,
                    problem=f"The figure \"{figure.text}\" does not appear in any finding or "
                            f"source, and is not shown as a calculation from figures that do.",
                    fix=f"If \"{figure.text}\" is computed, write the calculation beside it with "
                        f"the sourced figures it uses, e.g. \"$244 million ÷ $762 million ≈ 32%\". "
                        f"If it came from a source, cite it. Otherwise remove the figure and the "
                        f"claim that rests on it.",
                ))
        # A draft full of invented numbers needs a rewrite, not forty issues:
        # past the cap, one issue per section lists the rest.
        extra = [f for f in overflow if any(f.matches(h) for h in here)]
        if extra:
            issues.append(Issue(
                severity="major",
                section=heading,
                problem=f"{len(extra)} further figure(s) here appear in no finding "
                        f"or source: {', '.join(f.text for f in extra)}.",
                fix="Ground each against a cited source, show the derivation, or remove it.",
            ))
    return issues
