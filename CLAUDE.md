# Working notes for Claude

Architecture and usage live in [README.md](README.md). This file covers what the
README does not: where the work stopped, what is deliberately unfinished, and
the traps worth knowing before changing anything.

## Purpose

A portfolio project for AI engineering job applications. That shapes priorities:
**the value is in what can be explained about it, not in the reports it
produces.** Depth on provenance, fault tolerance and evaluation beats new
features.

## Setting up a new machine

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; bin/activate elsewhere
pip install -e ".[dev]"         # the [dev] extra is what brings in pytest
cp .env.example .env            # then add ANTHROPIC_API_KEY (and OPENAI_API_KEY for GPT runs)
pytest                          # all offline — no API key needed
```

Built on Python 3.14. Seven commands: `mas` (write a report), `mas-serve` (web
UI), `mas-worker` (section worker), `mas-eval` (score the pipeline), `mas-label`
(human labels for the judge), `mas-ablate` (vary the system, not the company),
`mas-mcp` (serve the pipeline to an AI agent over MCP).

`.env` is gitignored and has never been committed — it will not come across with
the repo, so the key must be added by hand on each machine.

## Where things stand

The pipeline works end to end against the live API, and the distributed,
resume, eval and ablation paths have all been verified live rather than only in
tests. `pytest` reports the test count; `git log` reports the rest -- a number
written here is stale by the next commit, so this file records what is true
rather than what is countable.

**As of 2026-09-10.** The web UI is the part that moved most recently: it shows
the fan-out and per-agent timings, runs the revision loop (`max_revisions`
defaults to 2 there, so the revise cycle actually fires), warns before a run
when the period is ambiguous for an offset-fiscal company, and lists the
evidence -- every finding with its sources, unsourced ones marked, every source
as a link. Reports now carry a Review status footer stating whether they shipped
approved. Deployment config is written and pushed but nothing is live yet.

**As of 2026-09-23.** The project now also runs on a Mac (Apple silicon,
Python 3.14.7), set up from a clean clone by the recipe above with nothing
changed. Two things differ from the machine described below and both matter:
`render.com` **resolves here** -- `dashboard.render.com` answers 200 in 0.3s --
so the deploy is unblocked on this machine and needs no hotspot; and Docker
now exists here via colima, which unblocked step 6 and let the image finally be
built. A live Databricks run the same day put
the pipeline through end to end at 15 model calls, inside the 15-25 the README
claims.

**As of 2026-10-12.** An MCP server (`mas-mcp`, optional extra) exposes the
pipeline to an agent over stdio: run, poll, read the evidence, browse the
gallery. **Verified live, not only against fakes** -- a Twilio Q2 2025 report
driven entirely through the MCP client: the gate refused the call without a
code, `run_report` returned a job id in 0.39s without blocking a 30.4s run,
polling showed the fan-out and the revise cycle, and the evidence came back
with the one unsourced finding of ten marked. Cost $0.0274, of which the
Reviewer took 83% on 2 of 13 calls -- the fifth run to land in the 79-84% band,
and the first on a non-HTTP surface.

The audit trail from that run is the thing to look at if the layer is ever
doubted: the refusal is recorded with `code=None`, every accepted call with
`code=***`, and the final record carries the run's cost. Neither the API key
nor the access code appears in it, which a test asserts.

Four things were found by *running* it rather than reading it, and all four are
worth knowing before changing that area:

- the Reviewer was fact-checking the generated Provenance footer and raising an
  objection no revision could ever satisfy (`report_body` in `agents/base.py`)
- `KNOWN_OFFSET_FISCAL` was missing three companies from the project's own eval
  suite, so every stored eval quietly asked 3 of 12 cases an ambiguous question
- the documented setup recipe could not work: pytest was never a declared
  dependency
- Hugging Face Spaces, the platform this file recommended, stopped being free

None of those were visible from the code. Prefer running the thing.

**As of 2026-12-07.** Claude is now the default provider (`MAS_PROVIDER`,
`src/mas/claude.py`): Haiku 5.5 drafts, Opus 5.5 reviews and judges, and
OpenAI remains one setting away with its setup unchanged. The adapter is
verified offline -- against a fake client and against the real `anthropic`
SDK over a mock HTTP transport -- and the whole graph runs on it. **First live
run the same day** (Datadog Q1 2025, n=1): 19 calls, 2m10s, **$0.27, ~7x a GPT
run**, the Reviewer 91% of it (Opus thinking at `high` effort: 8,261 output
tokens over 2 calls). Zero figures `check_figures` could not trace; issues went
9 -> 7 across the revision, graded 2 major / 5 minor with no blockers, and every
one was a real defect -- a merged range across market definitions, an
unsupported "fastest", SME relabelled as SMB. But the report was thin: search
retrieved the Q1 results release by title without its figures, so the writer
refused to state Q1 financials (correctly, by its rules) and padded with
caveats. **Search depth, not the model, is now the visible bottleneck.** The
revision pass rewrote 7 of 7 sections, consistent with the report-wide-issue
fan-out problem, though the output alone cannot confirm the cause. Every other
number in this file and the README was measured on OpenAI. The user's motive is report quality; the evidence so far does not
settle it either way (a stronger OpenAI writer, gpt-4o, was within noise on
NVIDIA, n=1), so a live comparison is owed before claiming Claude is better.
`ungrounded_figure_count` was added to the evals for exactly that: it is
`check_figures` over the published report, the one score no reviewing model
sets, so swapping the Reviewer does not swap the ruler.

The same day, **the OpenAI key in `.env` was found dead** -- a 401 on a free
`models.list` call, with the `.env` line itself well-formed. It worked on
2026-10-12. If Render holds the same key, new runs on the live demo fail too
(the gallery still serves).

**Later on 2026-12-07: the revision loop and research were fixed.**
- Mechanical issues (`check_figures`, `check_citations`) now name their
  section; the Reviewer's paraphrased section names are resolved onto real
  headings (`resolve_section`); an unapproved review with no issues publishes
  instead of re-reviewing an identical draft; the revise prompt carries the
  provenance and period rules. Offline-verified; the second live run's revision
  touched 6 of 7 sections, so the fan-out is no longer total.
- Research reads the top six source pages (`tools/fetch.py`, stdlib, with an
  SSRF guard on every hop) and shows only extraction a figure-dense excerpt.
  Verified on the real web without a model ($762M, guidance, cash flow from the
  release). Its effect on a report is **unmeasured**: the one live run since
  (n=1, $0.24, 18 calls) had DuckDuckGo return "No results found" for 3 of 5
  queries, the release among them, so search reliability -- not reading -- was
  the binding constraint. That run is also the first approval; see Known
  problems for why it means little.

**Later still on 2026-12-07: a report must answer the basic question.**
Search retries with backoff and the trace reports empty searches; research
checks for a *sourced* revenue figure for the period and, for a company that
publishes results, searches again for the release; a report still missing it
is never approved (a major issue if the figure is in the findings, a disclosed
coverage gap if research never found it -- no unanswerable issue either way).
Private companies are exempt. Live, n=1 each, $0.24 and $0.26: Datadog stated
"$762 million, up 25% [2]" with margins, cash flow and guidance; Stripe said Q1
revenue "is not publicly reported", invented nothing, and was approved.

**Datadog went unapproved for one reason**: all of its major issues were six
`check_figures` hits, and all six were derivations written out in the sentence
("$244 million ÷ $762 million ... about 32%. This is our calculation"). The
check told the writer to show its working and then could not recognise working
once shown -- an unanswerable objection of exactly the kind `report_body` was
added to stop. Fixed the same day; see the full-suite entry below.

**The first full suite on Claude** (2026-12-07, `evals/eval-20261207T205803Z.json`,
12 cases at the shipped setting of two reviews): 12/12 succeeded, $3.05 over
219 calls with the Reviewer 91% of it, 100% of findings sourced, 59 citations
per report (GPT baseline 27), revenue correct in 4/4 ground-truth cases, no
coverage gaps, ~0.6 empty searches per report, probes 4/4 with no false alarm,
and 1/12 approved (Databricks). Not comparable with the GPT baseline, which
scored first drafts; n=1 per company.

Its 36 ungrounded figures were all read by hand, and **all 36 were correct
arithmetic** (33 calculations, two "$43.0"-for-"$43.0 billion" shorthands, one
stated convention). So `check_figures` now accepts shown derivations
(`_derived_in` and `_written` in `agents/figures.py`). The rule's shape came from measurement,
not design, and each part has a reason recorded in the code:
- **written working is checked, not searched around**: when the sentence
  writes "A ÷ B", "A − B" or "A + B + C", a figure beside it must be that
  result (`_written`). Only sentences without written working fall back to
  searching nearby grounded figures, and then the full operation set needs
  calculation words, one operand in the figure's sentence or the one either
  side, and a next sentence lends its words only if it refers back ("This is
  our calculation: ...");
- operands are grounded or already derived, never invented, and count **as
  written, with no allowance for their rounding**, matched strictly;
- a derived figure covers restatements written to the *same precision* -- in
  its own section always, in other sections only with three significant
  digits ("$42.1 billion", not "88%");
- issues go only to the sections where the figure is actually unshown;
- "100%" is known when it is working ("100% less 90%"), never as a claim, and
  a whole number ending in zeros may round off by up to half a percent
  ("about 28,400" for 28,390) -- both were the whole of Datadog's remaining
  majors on the second live rerun.

**The first version overfit, and only a live run showed it.** Tuned on the
12 stored reports, it cleared 31 of 36 flags and let through 7% of planted
wrong calculation results. A live three-report run (Datadog, NVIDIA, Braze;
$0.71) took figure flags from 23 to 6 -- and `--plant-figures` on those fresh
reports let through **27%**, because the rule searched for any nearby pair that
fitted and the new reports, written to the new issue text, were dense with
worked arithmetic. The same run exposed issues raised in every section holding
a number rather than the one restating it bare (five issues from two bullets
on Datadog), and showed every remaining flag was again correct arithmetic.
After the fixes above: 4.1% / 7.4% of wrong calculation results and 0.6% /
2.7% of misquoted sourced figures get through (stored suite / fresh three),
and 32 of 36 false flags stay cleared. Both runs have now been tuned against;
the next live run is the next independent test. **Re-run `mas-eval
--plant-figures` on every stored result after any change to `figures.py`.**

**Four live runs of NVIDIA, Datadog and Braze** ($0.71, $0.85, $0.73 for the
three after the full suite; `evals/eval-20261207T212838Z.json`,
`...215230Z.json`, `...230254Z.json`):

| | full suite | run 2 | run 3 | run 4 |
| --- | --- | --- | --- | --- |
| figures flagged | 23 | 6 | 5 | 3 |
| open issues | 39 | 23 | 23 | 18 |
| blockers | 0 | 3 | 0 | 1 |
| approved | 0 | 0 | 0 | 0 |

Run 4 was the first with the Reviewer accepting cited source text and the
offset-fiscal cases on "Q4 FY2025". Its blocking issues: NVIDIA, a real
blocker (Data Center revenue described as outside the company total);
Datadog, a real major (market-definition claim no finding *or cited source*
states -- the new rule visibly applied); Braze, three `check_figures` majors,
all "$8.0 million − (−$21.56 million)" arithmetic, fixed afterwards and
verified offline only. So approval is now blocked by real defects in two of
three, and by nothing known in the third; whether Braze then passes needs a
live run.

**Then Braze alone, twice ($0.25, $0.28).** The first rerun's blockers were
three *unshown* shares ("about 96% of the quarter's total", the operands two
sentences back) -- the check working as designed, not misreading. Loosening it
to accept shares without working cleared two of three and let more planted
errors through, so instead the Writer's provenance rules now say what the
check accepts: a calculated figure carries its working in the sentence. The
Writer had only ever learned that from a flagged issue's fix text, too late
with one revision round. **The next Braze report was approved -- zero open
issues, zero flagged figures, the first approval of a public company in the
eval.** n=1, and contaminated: the rule's example quoted Braze's own figures
and the report copied the sentence nearly verbatim. The example now uses
made-up numbers; whether the rule works for companies it was not written from
is unmeasured until the next run.

**Then Datadog, uncontaminated ($0.24): approved too** -- zero open issues,
revenue right, 14 calculations shown, under the neutral example. Two of two
public companies approved since the Writer was told the rule (n=1 each). Its
density exposed three more holes in `--plant-figures` (9 of 177 misquoted
sourced figures let through), all fixed: an input to written working may not
be "derived" by the broad search ($4.06B less 25% vouched for a wrong $3.04B
operand) -- only sourced, a known copy, or a plain difference of figures
beside it; a change in points is never applied to an amount as a rate; and a
midpoint is offered only when the text names one. After them: 0 of 177 on
that report, no new flags on any stored run. Two known quirks remain: in a
sentence with two written calculations a wrong result may equal the *other*
one's, and a figure as coarse as "$0.05" is easy to hit by coincidence.

**Reading the reports found what no check could (2026-12-08).** Two approved
and two unapproved reports, read side by side by Claude (a second opinion,
not the human labels the judge needs): the unapproved Braze report was the
better one -- profitability, cash flow, backlog, the OfferFit deal -- while the
approved one was thin and approved largely for saying less; and **the approved
Datadog report called non-GAAP operating income GAAP** ($230M and 24%; GAAP
was $9M and 1%). Every check passed it, because every check trusts the
finding, and the finding cited a transcript that never said GAAP. Approval
measures consistency with the findings -- not correctness, not usefulness.

So research now checks each finding against the text it was shown for the
sources it cites (`agents/support.py`): re-cite to the source that states a
figure, unsource a finding whose figures no source states, and note a GAAP
label -- or a bare profit figure -- that the cited sentence does not support.
The extraction rules now say to state the basis as the source does or write
"(basis not stated)". Eval results keep page text (`evidence_of`), and
`compare` will not diff `sourced_finding_rate` across the change.

**One live run since ($0.27, Datadog):** the citation check fired zero times,
and the page text settled the earlier question -- the transcript says "Our Q4
operating income was $230 million for a 24% operating margin", "non-GAAP"
stated only once, earlier in the call. So the GAAP label was the model
mislabelling bare figures, not memory. That run stated the figure unlabelled,
which the bare-profit-figure note (added after) now marks, verified offline on
its saved evidence. Its only two majors were `check_figures` misreading "(($951M
+ $961M) ÷ 2)"; fixed, so that report now has no flags.

**Then Airbnb ($0.27), the last run the budget allowed:** revenue right, the
citation check again unsourced and re-cited nothing, and the basis note fired
twice -- both false positives, both fixed: bare "net income" (GAAP by
convention) and research's own "(GAAP/non-GAAP label not stated)" read as a
GAAP claim. Its two figure majors were correct arithmetic the check could not
read -- "about 11% ($529M ÷ $4.6B)", exactly 11.5%, and "$1.15 billion ($4.6B ÷
4)" -- fixed by allowing the rounding boundary when the working is written
beside the figure and by reading division by a plain count. What blocked it
was real: a full-year explanation presented as the cause of Q4's drop. **The
citation check has now fired zero times in two runs with page text** -- it may
be rare that a citation misses every figure, or two reports may be too few to
see it. The basis note is the part that has done work: it marked Datadog's
bare non-GAAP operating income, the actual error found by reading.

`ungrounded_figure_count` uses the new rule; results record `figure_check`, and
`compare` recounts an older-rule baseline from its stored evidence rather than
reporting the change of rule as better reports.

**The eval was scoring first drafts.** `mas-eval` and `mas-ablate` defaulted to
`--max-revisions 1` -- one review, no revision -- so every stored main-suite
result (all 6, 2026-09-03/04) is a first-draft score, and "0 of 12 approved"
never gave a report the chance to fix anything. Only the four `evals/revise-*`
experiments (at 3) ever measured the revision loop. Both now default to 2, the
setting the CLI and web ship; results record it, and `comparable()` flags a
change of setting, inferring it from `revisions_used` for files that predate
the field. Read any old figure with that in mind.

Each result now also stores the evidence (findings, sources, search health)
so later measures can rescore it, and four cases carry **ground-truth
revenue** verified against the companies' own income statements on
2026-12-07: Shopify $3,672M, Datadog $953,194K, Airbnb $2,778M, Confluent
$314,819K, all Q4 2025. `revenue_correct` is the project's first measure
against reality rather than against the findings. Open items:
- **The five offset-fiscal cases now ask for "Q4 FY2025"** (decided
  2026-12-07, after NVIDIA and Braze stumbled on "Q4 2025" in live runs), the
  reading every stored report had already chosen. They are scoreable but have
  **no ground truth yet** -- add it from each company's own filing, not from
  recall. `comparable` and `load_baseline` now match cases by company *and*
  period, so an older "Q4 2025" result is never diffed against them.
- **Confluent was acquired by IBM on 2026-03-17** and no longer reports. Its
  Q4 2025 case still has an answer; any later quarter would not, so it should
  move to the private tier if the eval period ever moves.

**Final full suite and the judge against human labels (2026-12-08).**
`evals/eval-20261208T095601Z.json`, $2.92: 12/12, **6 approved** (Shopify,
Datadog, Zscaler, Confluent, Stripe, Databricks; 1/12 the day before), mean
flagged figures 1.0 (3.0), citation check fired on 2 findings in 12 reports,
revenue right 3/4. **Confluent is a real miss**: its report used Q4 2024
figures and was *approved*, because research set `publicly_reports` false for
a company under acquisition, which skips the follow-up search and the
never-approve-without-revenue gate. The gate rests on one model judgement; a
deterministic answer (a case attribute, or a ticker in the sources) would
close it. Two of four probes failed on "credit balance too low"; rerun with
`--probes-only` afterwards, 4/4 caught and 0/1 false positives -- including
`unsourced_stated_as_fact`, the probe the Reviewer's acceptance of cited
source text could have weakened. The judge, replayed over the 11 human-labelled pairs
($2.19), agreed 7/11; on the 6 blind pairs, 4 agreements, 2 order-flip ties,
0 opposite picks; both opposite picks were on not-blind pairs, one of them
preferring the GAAP-mislabelled Datadog report.

## Next steps, in priority order

Ask which of these to take up rather than starting one unprompted -- they differ
a lot in cost and in how much of the user's own time they need.

1. **DONE 2026-09-24 -- the deploy is live.**
   https://multi-agent-research-k2ag.onrender.com, from the Blueprint, with
   the keep-warm running. See "Deployment: live since 2026-09-24" below.

2. **DONE 2026-09-24 -- the figure check fired on a real report.** It took
   n=3. The Datadog Q1 2025 run over the Redis/compose stack drafted a "13%"
   that appeared in no finding and no source, and `check_figures` raised it:
   *major*, section-less, exactly as designed. The two earlier runs (Shopify
   63 figures, Databricks 37) flagged nothing, so its live record is now one
   catch in three runs and still zero false positives.

   Read it for what it is. One catch is not a hit rate, and the check still
   cannot tell a derived figure from an invented one -- "13%" may well have
   been a legitimate derivation the writer failed to show, which is precisely
   why it raises major and offers the derivation route. What the run does
   settle is the thing n=1 could not: the check earns its place on a real
   report rather than only on the probe suite.

   Note what made it legible. The CLI had been swallowing severity labels
   (see Traps), so before that fix this would have printed as a bare
   `!  report:` and been indistinguishable from a Reviewer complaint. The bug
   fix is what let the mechanical catch be recognised as one.

3. **DONE 2026-09-24 -- cost and token tracking per agent.** `cost.py` holds a
   thread-safe `Ledger`; `ask`/`ask_text` take a `meter` from `Deps`, so agents
   still never import it. Structured calls needed `include_raw=True`: the
   parsed pydantic object carries no usage, and dropping the raw message under
   it is what made a run unmeasurable. Printed by `mas` and shown on the page.

   **The finding is where the money goes.** A live Confluent Q2 2025 run: 18
   calls, $0.04, and the **Reviewer spent ~75% of it on 2 of the 18 calls** --
   review is the one step on gpt-4o, at roughly 16x gpt-4o-mini per token.
   Counting calls, which is all this project could do before, pointed at the
   Writer and was exactly wrong. Worth telling people.

   Two honesty choices, both deliberate: an unpriced model reports tokens and
   *no* cost rather than $0.00 (a measure that moves the wrong way is worse
   than one that does not move), and a `--distributed` run says it counted only
   the orchestrator's calls, because workers keep their own ledgers. Prices
   were verified against OpenAI's published pricing rather than recalled -- the
   same discipline the hosting table and `period.py` needed.

4. **DONE 2026-09-24 -- the findings are the first thing a reader meets.**
   They were buried in commit messages and two thirds of the way down the
   README. "Four things running it taught me" now sits directly under the
   architecture diagram, before the agent table and the quick start.

   Four, not two: the original pair (the fact-checker validating fabrications,
   the judge preferring fabrication) plus the two this day produced -- that the
   mechanical figure check and the model reviewer fail in *different*
   directions, and that counting calls pointed at the wrong agent for cost.
   The through-line is stated once and is the actual pitch: none of the four
   was visible from reading the code.

5. **Validate the LLM judge -- deferred, and unblocked.** (2026-12-08: the
   re-scoring path, `rescore_drafts`, was showing the judge drafts *without*
   their evidence -- the setup that scored fabrication 5/5 -- because no stored
   run kept evidence until 2026-12-07. Fixed and tested. Five stored Claude
   reports, two approved and three not, then all scored 3 overall, 4
   grounding and 2 non-redundancy on the Opus judge ($0.35): the absolute
   scores cannot see an approval's worth of difference, as recorded below,
   but every report losing on repetition is a consistent signal nothing else
   in the pipeline raises. The pairwise path, `compare_reports`, had the same
   flaw -- two drafts, no evidence, a rubric asking about "a finding below" --
   and it is the one `mas-label score` uses, so the human-agreement number would
   have measured a judge blind to grounding. Fixed: each report is shown its own
   evidence, swapped with it; without evidence for both, grounding leaves the
   rubric and the score output says so. **The 28 existing pairs come from
   September runs that kept no evidence**, so their agreement will cover every
   criterion but grounding; pairs built from 2026-12-07 results onward carry it.
   And the labeller showed each report's **first 2,200 characters** -- title
   and executive summary, a seventh of a report -- while the judge read all of
   it, so agreement would have compared different readings; that is also where
   "~20 minutes" for 28 pairs came from. Reports now open in full in a pager.
   Twelve pairs with evidence, from the Claude runs, are in
   `evals/labels-claude.json` (`mas-label build --evidence-only`); at 3-5
   minutes a pair read properly, that is 40-60 minutes of labelling.
   **Labelled 2026-12-08 by the user** (11 of 12; the most-discussed pair
   skipped; 5 marked not blind because Claude had shown and judged one side
   earlier in the session). Against the run each report came from: the user
   preferred the newer run in 5 of 11 -- no visible gain from the day's
   changes to a human reader -- and the report with fewer open Reviewer issues
   in 5 of 11. In both pairs with an approved report, the unapproved one won
   (0 of 2, both not blind). n=11, one labeller who built the project, pairs
   sharing reports; but nothing here says approval or open-issue counts track
   what a reader prefers. The judge has not yet been scored against these:
   `mas-label score --labels evals/labels-claude.json`, about 22 calls.) 28 pairs are built and
   committed, so no further eval runs are needed. It waits only on the user
   spending ~20 minutes in `mas-label`. Lower priority than it looks: the
   ablation already validated the judge where it counts.
6. **DONE 2026-09-24 -- Redis broker and Docker Compose both run.**
   `distributed/redis_broker.py` implements `Broker` over Redis: a Lua script
   per mutation, because `EVAL` is atomic and that is what buys the same
   property `BEGIN IMMEDIATE` buys in SQLite. `pending` is a ZSET scored by
   `created_at`, so a reclaimed task returns to its place in the order rather
   than the back of a queue; `running` is scored by lease expiry so
   `reclaim_expired` is one range query.

   **The protocol claim is now proven rather than asserted**: all twelve
   conformance tests pass against both backends, with no change to any test
   body -- registering the backend was one `BACKENDS` entry. `open_broker()`
   picks the backend from the queue string so `mas` and `mas-worker` cannot
   read one `--queue` differently.

   `docker-compose.yml` stands up Redis, two workers and an orchestrator.
   Verified live: a Datadog Q1 2025 report where two *containers* with
   separate filesystems split the drafting over one Redis queue. Still not a
   speedup, and the file says so.

   `redis` is an optional extra, not a runtime dependency -- `SqliteBroker`
   remains the default so a laptop run needs nothing installed. The image
   carries the client because it is also the worker image; the conformance
   suite skips the Redis backend when no server answers, so `pytest` stays
   green offline. Both were found by running it: the first compose boot died
   on `ModuleNotFoundError: redis` because the extra was not in the image.

Not on this list, deliberately: **more replicates so the eval can resolve small
prompt changes.** It would cost 3x per experiment to detect effects that did not
matter; the resolution limit is documented instead.

## Deployment: live since 2026-09-24

**https://multi-agent-research-k2ag.onrender.com** — Render free tier, Docker,
access mode `gallery`, one instance, deployed from `render.yaml` as a Blueprint
so the service is reproducible from the repo rather than from remembered
dashboard clicks.

Verified against the live URL, not assumed: `/api/health` answers 200, all four
gallery reports serve with their provenance counts, a submit without a code is
refused with 403, and both of that day's fixes are present (the MongoDB fiscal
warning, and `Cache-Control: no-store` on the page).

**The amd64 build passed first time**, in 52.8s. The image had only ever been
built arm64 under colima, so that was the one risk local testing could not
retire; it is retired now.

`DEMO_URL` is set as a repository secret, so `.github/workflows/keep-warm.yml`
pings `/api/health` every ten minutes. Say out loud why that is not gaming the
free tier: 750 instance-hours a month against a month of at most 744 means one
service staying awake fits *inside* the allowance.

**What exists** (all on `main`, pushed to `github.com/Mriks42/Multi-Agent-Orchestration-System`):

- `Dockerfile` -- one image for every host. Runs as UID 1000 and defaults to
  port 7860 because Hugging Face wants both; reads `$PORT` so Render, Lightsail,
  EC2 and Fargate all work unchanged. **Built and run locally on 2026-09-24**
  (colima, linux/arm64): it built clean on the first attempt, served
  `/api/health` and the gallery, and `id` in the container reports uid 1000.
  The Render build is no longer a gamble -- though it builds amd64 there, and
  only the platform can prove that. One change since: the image installs the
  `redis` extra, because it is the worker image too.
- `render.yaml` -- Blueprint, `plan: free`, `numInstances: 1`, both secrets
  `sync: false` so the file describes the deploy without containing the key.
- `.github/workflows/keep-warm.yml` -- pings `/api/health` every 10 minutes.
  Needs a `DEMO_URL` repo secret; exits quietly without it.
- `web/access.py`, `web/gallery.py`, `gallery/*.json` -- four real saved reports.
  Replaced 2026-12-08 with Claude reports from `evals/eval-20261208T095601Z.json`
  (Shopify, Datadog, Stripe approved; Snowflake not, its three open issues all real
  Reviewer catches about an unsupported GAAP label), built
  from the eval's drafts and evidence. The eval keeps no per-agent timings or
  cost breakdown, so these entries have empty `steps` and show only each
  report's recorded total cost; a regenerated entry from a live web job would
  carry both.

**The three steps left for the user:** create the Blueprint at
dashboard.render.com, paste `OPENAI_API_KEY` and `MAS_ACCESS_CODE` when asked,
then set `DEMO_URL` as a GitHub secret to start the keep-warm.

**Their network blocks `render.com` at DNS.** Measured on 2026-09-10: the local
resolver returns NXDOMAIN for `render.com` while `github.com`, `huggingface.co`
and `google.com` all resolve, and `8.8.8.8`/`1.1.1.1` resolve it fine. It is a
narrow block on Render's own domain -- almost certainly the university network
(the machine is on ASU's AD). `onrender.com` is **not** blocked, so a deployed
app is reachable from there; only the dashboard is not. A phone hotspot for the
one-time setup is the fix. Do not suggest changing DNS on a managed machine.

**Why Render and not the others, as of September 2026.** The free-hosting
landscape collapsed and an earlier version of this file recommended a platform
that no longer works:

| | status |
| --- | --- |
| Hugging Face Spaces | **Docker SDK needs PRO** (~$9/mo) since July 2026; new free accounts cannot select CPU Basic at all |
| Fly.io | no free tier for new users since October 2024 |
| Koyeb | free tier closed to new signups after the Mistral acquisition, early 2026 |
| Render free | 750 instance-hours/month; spins down after 15 min idle, 30-60s cold start |
| Railway | ~$5/mo of credit, then paid |
| AWS Lightsail | $5/mo flat, and puts "deployed on AWS" on a CV |

Render's cold start is the only real objection, and the keep-warm answers it:
750 hours a month against a month of at most 744 means one service staying
awake fits *inside* the allowance rather than evading it. Say that out loud
rather than hiding it -- it looks like gaming a free tier and is not.

**Serverless is still out**, for the original reason: a report takes 25-40s on a
background thread with in-memory job state, so the submit and the first poll are
different requests and nothing guarantees they reach the same container. API
Gateway also times out at 29s. Lambda, Vercel and Netlify all fail on this.

**One instance, always.** No autoscaling, no load balancer, no `--workers`. A
second replica answers polls for jobs it has never heard of. `SqliteBroker` is
the upgrade path if it ever needs to outlive a process.

**A lesson worth keeping.** The platform advice in this file was stale and was
followed without checking, which nearly cost the user a wasted afternoon on a
dead end. Hosting free tiers change every few months. Verify pricing and
availability against the web before recommending a platform, the same way
`period.py`'s fiscal dates were checked against filings after recall got one
wrong.

## Known problems, stated plainly

- **The writer invents figures, and the system detects rather than prevents
  it.** Still the project's central unsolved problem, but narrower than it was.
  `check_figures` (`agents/figures.py`) parses every material figure -- currency,
  percentage, magnitude -- out of the draft and matches it against the findings
  and sources, raising an issue for anything grounded in neither. Against the
  probe suite with a reviewer that approves everything, the mechanical checks
  alone now catch 3 of 4 planted defects, up from 1. **It has now caught one
  live too**: a "13%" grounded in nothing, on the Datadog run of 2026-09-24 --
  the third live run to exercise it. What it does **not** do:
  - It recognises a derived figure only when the working is shown beside it
    (since 2026-12-07; see the full-suite entry above). Unshown arithmetic, or
    arithmetic written in words ("a three-point tailwind"), is still flagged,
    which is why it raises "major" and not "blocker". Accepting arithmetic
    lets some wrong numbers through by coincidence -- up to 2.7% of misquoted
    sourced figures and 7.4% of wrong calculation results, by `--plant-figures`.
  - It says nothing about attribution. A figure can be grounded and still stated
    too flatly; that is the UNSOURCED rule's job, and the one probe the
    mechanical checks still miss (`unsourced_stated_as_fact`) is exactly that
    case -- 4,000 is in the findings, only the wording is wrong.
  - Only *material* figures are checked. Bare counts, years and quarter labels
    are skipped deliberately: a false positive costs the writer a revision it
    needed for a real defect.
  - **It has no opinion about consistency.** Each figure is matched against the
    evidence on its own, so two figures that are both grounded and mutually
    contradictory both pass. The live Databricks run of 2026-09-23 is the
    worked example: the draft carried a $5.4bn Q4 2025 revenue run-rate and a
    $4.8bn December 2025 run-rate, both traceable to the evidence, and
    `check_figures` raised nothing while the Reviewer raised both as blockers.
    The two checks catch **disjoint** classes -- mechanical grounding and
    model-judged coherence -- which is the argument for keeping both, and a
    better one than "the mechanical check caught a fabrication" would have
    been. Worth telling people.
  - **It compares the draft against the findings, not against reality** -- the
    same limitation already recorded below for the Reviewer. A wrong figure
    that research collected is a figure the check will happily approve. This
    also rules out `--no-search` as an adversarial test of it: the writer takes
    its figures from the invented findings, so they match and pass.
- **No GPT-reviewed report has ever been approved** -- 0 of 12 in the full
  suite, every run, and none of the live runs since -- eight of them as of
  2026-09-24, across the CLI, the web UI and the compose stack. **The first
  approval came on 2026-12-07 from the Opus Reviewer, and it proves little**:
  search failed on 3 of 5 queries, the Q1 release never reached the evidence,
  and the approved report contained no Q1 revenue at all -- accurate about what
  it had, silent on the question asked. Approval checks consistency with the
  findings, never completeness against the request; and a new Reviewer is a new
  ruler held to the same bar. Largely downstream of
  the above: the reviewer keeps finding invented figures and is right to. Worth
  knowing that approval also requires no *major* issues, so a single substantive
  gap blocks a report; that bar is a judgement call rather than a bug.
  Do not chase this number -- the way to move it is to lower the bar. What was
  worth fixing was the *disclosure*: the published report now carries a Review
  status block stating that it shipped unapproved and listing what is still
  open (`stamp_review` in `agents/writer.py`). Note that `check_figures` raises
  `major`, so it can only push approval further away; that is the intended
  trade, and the reason approval rate is not a goal.
- **Severity assignment is inconsistent.** Redundancy has been seen labelled
  "blocker" when the prompt reserves that for factual errors. A real run,
  though, produced only genuine fabrications as blockers -- so this is
  occasional, not systematic. Do not generalise from blocker counts without
  reading the issue text, which the eval does not currently store.

## Three prompt experiments that failed

The reviewer repeatedly spends its whole revision budget on claims no finding
can support: the writer rewords them, the reviewer objects again. Three attempts
to fix it, measured over the same four companies at `--max-revisions 3`:

| variant | open issues | unattributed | citations |
| --- | --- | --- | --- |
| original | 17 | 1.75 | 32.2 |
| "delete unsupported material" | 7 | 4.25 | 27.0 |
| the same, plus a hedging carve-out | 9 | 3.50 | 21.8 |
| reviewer marks each issue delete/revise | 14 | 4.75 | 25.0 |

Every variant traded fabrication-resistance for fewer complaints: fewer
citations and more figures asserted without attribution. All three were
reverted. The original prompt scores best on the metrics this project actually
cares about, and open issues counts reviewer complaints rather than report
quality.

The honest reading is that the noise exceeds the effects -- see the resolution
note under Traps. Do not retry this without more replicates per condition.

## The two findings worth telling people

Both came out of running the thing rather than reading about it, and both are
currently buried in commit messages.

**The fact-checker validated fabrications.** The Reviewer checks the draft
against the findings, so when research invented figures, the fact-checker
faithfully approved them -- and flagged the writer's honest "not disclosed"
hedges as unsupported instead. Fixed by propagating provenance: unsourced
findings are marked, the writer must attribute them, and every report carries a
footer counting what is actually backed by a source.

**The LLM judge preferred fabrication.** Tested against a `--no-search` control,
it scored a report with zero citations 5/5 on "grounding" and 5 overall, above
the properly sourced baseline's 4. The cause was a design error: the judge was
asked whether claims were traceable to evidence while being shown no evidence.
Given the findings and sources, it scores the fabricated report 2/5 on
grounding -- verified on three companies.

## Known limitations — deliberate, not oversights

Do not "fix" these without discussing; each was a considered trade-off.

- **The Reviewer checks the draft against the evidence, not against reality.**
  The evidence is the findings plus the text of the source a claim cites (the
  latter since 2026-12-07: findings alone made it object to cited, stated
  facts the Writer had been told to use). If research collects something
  wrong, the fact-checker will faithfully approve it. Provenance labelling mitigates this; only an independent verification pass
  would solve it.
- **The judge's absolute scores barely vary across reports from this pipeline.**
  Calibration anchors were tried and moved every score in lockstep (4 -> 3)
  without creating spread. The likeliest reason is that twelve reports from one
  pipeline genuinely are alike; the judge discriminates fine when there is a
  real difference. Use it for large quality gaps, not fine ones.
- **`unattributed_figure_count` measures hedging, not truth.** On Shopify the
  fabricated report scored *better* than the real one, because with nothing
  sourced the writer hedges everything. Fine as a within-pipeline signal,
  unreliable as a fabrication detector.
- **`sourced_finding_rate` is a tripwire, not a ruler.** It measures whether *a*
  source exists, not whether it is any good -- a speculative blog post counts the
  same as an earnings release, which is why private companies score 100%
  alongside NVIDIA. So it cannot rank normal reports, but it goes cleanly to 0.0
  on a fabricated one. Useful as an alarm, never as a quality score.
- **No fiscal calendar.** `period.py` insists on a year and warns on companies
  with known offset fiscal years, but a real calendar needs per-company data the
  project does not have. `KNOWN_OFFSET_FISCAL` is a curated list of eleven
  names, not a database -- any company outside it gets no warning, and there are
  hundreds. Treat a missing warning as "not checked", never as "calendar year".
  MongoDB was added on 2026-09-24 after a live run asked it for "Q1 2025" and
  got no warning: its Q1 FY2025 is the quarter ended 30 April 2024, so the
  calendar reading is a year out. Verified against the filings. That is the
  gap working as designed rather than a bug -- the list only knows what it has
  been told -- but it is worth adding a name each time one is found.
  The list was wrong about the project's own eval suite until 2026-09-10:
  Snowflake, Zscaler and Braze all run offset years and none were flagged, so
  **every stored eval before that date asked three of its twelve cases an
  ambiguous question**. Do not read a period-related result from those runs
  without allowing for it. A test now pins the eval companies and the web page's
  suggested examples against the list so the two cannot drift apart again.
- **Drafting is two waves, and the second one costs a round-trip.** Body
  sections go first in parallel; summarising sections follow with the bodies as
  siblings, so the executive summary can refer to the report instead of
  repeating it. Whether it reduced repetition is unmeasured -- the judge scored
  `non_redundancy` identically before and after, and that criterion does not
  vary, so the change is kept on reasoning rather than evidence.
- **The web job store is in-memory and single-process.** Jobs vanish on
  restart and do not span workers. Deliberate for a one-instance demo;
  `SqliteBroker` is the upgrade path if it ever needs to outlive a process.
- **Distribution is not faster** for a single report (30s vs 24s threaded).
  Broker round-trips cost more than they save. It buys fault tolerance and
  throughput across many reports — claim those, not a speedup.

## Traps

- **A model line in `.env` beats `MAS_PROVIDER`.** An explicit model always
  wins over the provider's defaults (that is how runs mix providers), so a
  leftover `MAS_MODEL=gpt-4o-mini` silently keeps a "Claude" setup drafting on
  GPT while the judge -- unset -- goes to Claude. The CLI banner prints the
  models in use; read it.
- **Current Claude models reject sampling parameters.** `temperature` is never
  sent on the Claude path, so a Claude judge is pinned by model id alone and
  its repeat scores of one report can vary. Depth is `effort` instead.
- **The SDK's `parse` validates before the stop reason can be read.** A refusal
  or a reply truncated at `max_tokens` surfaces as a pydantic `ValidationError`
  inside the SDK, not as a `stop_reason` -- `claude.py` converts it to a named
  error. Plain-text calls do get to check `stop_reason`, and do.
- **LangGraph warns that checkpoint deserialisation of `mas.state` types will
  be blocked in a future version** ("Deserializing unregistered type
  mas.state.Source from checkpoint"). Today it only warns; after a LangGraph
  upgrade `--resume` could fail to load saved runs. The fix is registering the
  types in the serializer's allowed modules -- not done yet, check the
  installed LangGraph's API before writing it.
- **DuckDuckGo search fails silently under load.** Three of five queries came
  back "No results found" on a run made minutes after several others; the
  search tool logs a warning and returns nothing, by design. A report built on
  two queries looks the same as one built on five unless the warnings are read.
- **Haiku 5.5 has a price tier**: $0.50 / $2.50 above 100K prompt tokens. The
  table holds the base rate, and the ledger marks any call past the line
  unpriced rather than under-reporting. Prompts here are far below it.

- **The MCP SDK renamed `FastMCP` to `MCPServer` in 2.x.** v1 code importing
  `mcp.server.fastmcp` dies with a message pointing at the migration guide.
  `mas/mcp/server.py` targets 2.x, and `Tool.inputSchema` is `input_schema`
  there too -- the rename is not only the class. Check the installed version
  before writing against remembered API names, the same discipline the hosting
  table and the price table needed.
- **An optional extra must not break `test_every_module_imports`.** That test
  walks every module under `mas.` and imports it, so a top-level `import mcp`
  in `mas/mcp/server.py` would fail the suite on a default install. The SDK is
  imported inside `build_server`, mirroring how `redis_broker.py` imports its
  client, and `tests/test_mcp.py` guards with `pytest.importorskip`. Verified
  by running the suite with `sys.modules["mcp"] = None`: the MCP tests skip and
  every entry-point test still passes.

- **Never run with a fictional company** (`"Company X"`). Search finds nothing,
  the model invents everything, and the report looks plausible and is entirely
  fabricated. Use real, publicly reporting companies.
- **The README drifts.** Twice it fell out of date without being noticed. Audit
  it against the filesystem after any structural change:
  ```bash
  find src tests -name "*.py" ! -name "__init__.py" -printf "%f\n" | sort -u \
    | while read f; do grep -q "  $f" README.md || echo "NOT LISTED: $f"; done
  ```
  Sample CLI output in the README rots silently — re-read the examples whenever
  output format changes, since nothing checks those automatically.
- **`--no-search` produces fully fabricated reports.** Fine for wiring tests,
  never for evaluating quality. It is also **not** an adversarial test of
  `check_figures`: the writer draws its figures from the invented findings, so
  they match the evidence and pass.
- **A re-read from disk is useless if the browser does not ask.** `index.html`
  is re-read per request, but the response carried no cache headers, so the
  browser served its own copy and a corrected page kept rendering the previous
  JavaScript until a hard refresh. That looks exactly like a fix that did not
  work, and it wasted a round of "is it fixed yet?" on 2026-09-24. The route
  now sends `Cache-Control: no-store` and a test pins it.
- **`mas-serve` does not reload Python.** `index.html` is re-read from disk on
  every request, so HTML and CSS changes appear on a browser refresh -- but
  every `.py` module was imported at startup. After changing agent, web or
  access code, restart the process or the user is testing the old build while
  reading the new page. Cost real confusion once. `--reload` while iterating.
- **A pydantic body model must live at module level in `web/app.py`.** That file
  has `from __future__ import annotations`, so FastAPI resolves body types by
  name against module globals. A model defined inside `create_app` is invisible
  there and the route silently degrades to treating the body as a query
  parameter -- every request answers 422, with no error at startup to explain it.
- **Verify hosting and pricing facts against the web before recommending one.**
  Free tiers change every few months and this file has already been wrong once:
  it recommended Hugging Face Spaces, which stopped offering Docker on free
  accounts in July 2026. The same applies to any fiscal or pricing fact -- recall
  produced a wrong fiscal year for Snowflake here, caught only by checking
  filings.
- **More revisions do not produce better reports.** At `--max-revisions 3` the
  same four companies finished with *more* open issues than at 1 (17 vs 13),
  took 50% longer, and were approved exactly as often: never. All four used
  every revision without converging. Each rewrite is a fresh chance to invent
  something new, so the loop treadmills rather than converging. Keep the
  default at 1-2; raising it costs calls and buys nothing measurable.
- **The eval suite cannot resolve small prompt changes.** Four companies, one
  run each, is enough to detect a fabricated report against a researched one --
  the gap there is enormous -- and nowhere near enough for a prompt tweak.
  Datadog's `unattributed_figure_count` swung 2 / 10 / 5 / 11 across four runs
  of near-identical code. Any effect smaller than that is noise. Before
  believing a prompt result, replicate it; `evals/revise-*` holds the four runs
  where this was learned the expensive way.
- **A measure that moves the wrong way is worse than one that does not move.**
  `mas-ablate` reports correct/blind/inverted for exactly this reason. An
  earlier version called any difference "separates", which scored an inversion
  as a success.
- **Check how many cases a stored eval covers before quoting its aggregates.**
  `--smoke` runs only NVIDIA and Stripe, so their summary figures are two
  reports, and their high/low coverage breakdown is one company per tier. Read
  `len(result["cases"])` rather than assuming a run is suite-wide.
- **`rich` eats square brackets, including the model's.** `console.print`
  parses `[...]` as markup, so a severity label or a model-written citation
  marker like `[2]` vanishes silently unless escaped. This shipped and lasted:
  every CLI run printed its issues with **no severity at all**, and the README
  documented sample output the code could not produce. It went unseen because
  the markdown report footer renders severity correctly, and that is where it
  was being read -- the terminal and the file disagreed and only the file was
  checked. Fixed on 2026-09-23 with `rich.markup.escape`; `tests/test_cli_output.py`
  asserts on rendered text, because the f-string looked right the whole time it
  was wrong. Escape anything the model wrote before printing it.
- **An optional extra is not optional inside the image.** The first compose
  boot died on `ModuleNotFoundError: redis`: the client is an extra in
  `pyproject.toml` but the `Dockerfile` installs `requirements.txt`, which
  deliberately has no server dependencies. The image now installs it
  explicitly, because the image is the worker image too. Anything reached only
  through an extra needs checking against the image, not just the venv.
- **Heredocs mangle `\n` inside Python string literals.** Several edits broke
  this way; use the Edit tool for anything containing escape sequences.
- **Label with `mas-label`, not by editing `evals/labels.json`.** Hand-editing
  works and the tool reads it, but opening the file puts both drafts in front of
  you at once, which makes the judgement less independent. Rebuilding pairs also
  reassigns ids, so labels written against an older id format are dropped.

## Conventions

- Tests run fully offline against a scripted fake model (`tests/conftest.py`);
  no test may require an API key or network.
- Models, search and the broker are injected through `Deps` — never imported
  directly inside an agent.
- Every claim in the README that can be checked mechanically should be, and has
  been: test counts, file lists, line references.
- Live verification matters. Numbers quoted in commits and the README (45s→24s,
  22s→8s resume, 100% probe catch rate) come from real runs, not estimates. Keep
  it that way, and say "n=1" where it is one run.
