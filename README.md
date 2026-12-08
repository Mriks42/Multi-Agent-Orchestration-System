# Multi-Agent Orchestration System

Four specialised agents collaborate to produce a market research report. Built on
[LangGraph](https://langchain-ai.github.io/langgraph/), running on Claude by default or on
OpenAI with one setting — see [Choosing a model provider](#choosing-a-model-provider).

**[Live demo](https://multi-agent-research-k2ag.onrender.com)** — four saved
reports are readable without a code, including the evidence behind every
finding. Running a *new* one spends API credits, so that needs a code.

```
                            ┌──▶ write_section ──┐
                            │                    │
START ──▶ research ──▶ planning ──▶ write_section ──▶ assemble ──▶ reviewer ──▶ END
                            │                    │       ▲             │
                            └──▶ write_section ──┘       └── revise ───┘
```

Sections are independent LLM calls, so they fan out and run concurrently, then
merge through a reducer on `sections`. Measured on a 7-section report: **45s
sequential → 24s concurrent (1.9x)**. Not more, because research, planning and
review remain sequential — only the drafting phase parallelises.

With `--distributed`, that same fan-out dispatches to **separate worker
processes** through a shared queue instead of threads — see
[Running it distributed](#running-it-distributed).

## Four things running it taught me

These are the parts worth reading. Each came from running the system against a
case where the right answer was already known, and **none was visible from
reading the code**.

**The fact-checker was validating fabrications.** The Reviewer checks the draft
against the findings, so when research invented figures it faithfully approved
them — and flagged the writer's honest "not disclosed" hedges as unsupported
instead. The safety check was inverted: it punished caution and rewarded
confidence. Fixed by propagating provenance through the state, so unsourced
findings are marked, the writer must attribute rather than assert them, and
every report carries a footer counting what a source actually backs.

**The LLM judge preferred fabrication.** Against a `--no-search` control it
scored a report with zero citations 5/5 on "grounding" and 5 overall, above the
properly sourced baseline's 4. Not a limit of LLM judges — a design error: it
was asked whether claims traced to the evidence *while being shown no
evidence*. Given the findings and sources, it scores that same report 2/5 on
grounding, verified across three companies.

**Two checks that overlap on paper catch different things in practice.**
`check_figures` asks whether a number is grounded; the Reviewer asks whether the
draft is coherent. On a live Databricks run the draft carried two revenue
run-rates — $5.4bn and $4.8bn — that were each traceable to the evidence and
contradicted each other. The mechanical check passed both, correctly, because
each one individually appears in the findings. The Reviewer caught both. Keeping
the cheap deterministic check *and* the expensive model is not redundancy; they
fail in different directions.

**Counting calls pointed at the wrong agent.** A default run is ~18 model calls
and about four cents, and the Reviewer makes 2 of those calls while spending
roughly three quarters of the money — review is the one step on the stronger
model, at ~16x the token price. Until tokens were actually measured the only
available proxy for cost was the call count, which pointed squarely at the
Writer. See [What a run costs](#what-a-run-costs).

## The four agents

| Agent | Responsibility |
| --- | --- |
| **Research Agent** | Plans search queries, runs them, reads the most promising pages, distils it all into `Finding`s tied to their sources |
| **Planning Agent** | Turns findings into an outline: sections, purpose, key points, target length |
| **Writer Agent** | Drafts each section from the outline and findings; on revision, rewrites only what was flagged |
| **Reviewer Agent** | Fact-checks the draft against the findings, flags unsupported claims, approves or sends it back |

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows; use bin/activate elsewhere
pip install -e .
cp .env.example .env                                # then add your ANTHROPIC_API_KEY

mas --company "Shopify" --quarter "Q1 2025"
```

The report is written to `reports/shopify-q1-2025-<date>.md`. A real run:

```
Market research report: Shopify — Q1 2025
draft model gpt-4o-mini | review model gpt-4o | up to 2 revision(s)

  OK Research Agent — 15 sources -> 8 findings
  OK Planning Agent — Executive Summary | Financial Performance | Business Growth ...
  OK Writer Agent — 5 of 7 section(s) drafted in parallel; 2 summarising section(s) follow
  OK Writer Agent — pass 1, 7 section(s) drafted
  OK Reviewer Agent — changes requested (3 issue(s), 3 unsupported)
  OK Writer Agent — pass 2, 3 of 7 section(s) revised
  OK Reviewer Agent — changes requested (10 issue(s), 10 unsupported)

Published with 10 unresolved issue(s) — revision budget was exhausted.
  ! [blocker] Executive Summary: The statement "This rise in operating margin
    indicates improved operational efficiency and effective cost management as
    Shopify scales its operations" is unsupported by the findings.
  ! [blocker] Financial Performance: The statement "indicating robust demand
    across its platform" is unsupported by the findings.
  ... 8 more, all of the same kind

Cost
  Reviewer Agent   2 call(s)    8,610 in   1,013 out    $0.0317
  Writer Agent    10 call(s)   22,340 in   2,874 out    $0.0051
  Research Agent   2 call(s)    1,909 in     431 out    $0.0005
  Planning Agent   1 call(s)      791 in     659 out    $0.0005
  ----------------------------------------------------------
  total           15 call(s)   33,650 in   4,977 out    $0.0378
```

That is one real run on 2026-09-24 — on OpenAI, before Claude became the
default — pasted rather than composed, and it shows
two things worth not hiding. **The revision made the issue count worse** — 3
before, 10 after — which is the documented behaviour, not a bad day: each
rewrite is a fresh chance to write a sentence the findings do not support,
which is why the default stays at 2 (see [How it works](#how-it-works)). And **every one of the 10 is an unsupported
*interpretation*** — "indicating robust demand", "underscores the
effectiveness" — rather than a wrong number. The prompt reserves `blocker` for
factual errors, so the severity is arguably too high; that inconsistency is
known and is why blocker counts are never read without reading the text.

**That ending is the normal one, and it is deliberate.** Every GPT-reviewed
report has shipped unapproved: approval requires no blocking *or major* issues,
so a single substantive gap holds a report back, and the Reviewer keeps finding
real ones. The first approval came on 2026-12-07, from the Opus Reviewer — and it
is worth less than it sounds. Search failed on three of five queries that run, the
earnings release never reached the evidence, and the approved report said nothing
about Q1 revenue. Approval means *consistent with the findings*, not *answers the
question*; and a new Reviewer is a new ruler held to the same bar.
Lowering that bar would raise the number and teach you nothing. The report ships
anyway, carrying a Review status footer that says it was published unapproved
and lists what is still open — a reader is told rather than left to assume.

**Use a real, publicly reporting company.** A fictional name gives the Research
Agent nothing to find, and the model will invent a company from scratch — the
Provenance footer then reports that nothing is sourced.

## Choosing a model provider

```bash
MAS_PROVIDER=anthropic    # the default
MAS_PROVIDER=openai       # the original setup, unchanged
```

| role | `anthropic` | `openai` |
| --- | --- | --- |
| drafting (Research, Planning, Writer) | `claude-haiku-5-5` | `gpt-4o-mini` |
| review (Reviewer) | `claude-opus-5-5` | `gpt-4o` |
| judge (evals only) | `claude-opus-5-5` | `gpt-4o-2024-11-20` |

The split is the same on both: a cheap model for the high-volume drafting, a
strong one for the step that decides whether a claim is supported. Each model's
name picks its own provider and key, so the two can be mixed —
`MAS_JUDGE_MODEL=gpt-4o-2024-11-20` keeps the judge on GPT while Claude writes,
which is the fair way to compare the providers: one fixed judge for both sides.

No agent, node or edge changed to add Claude. The agents only ever call
`invoke` and `with_structured_output` on a model handed to them through `Deps`;
[claude.py](src/mas/claude.py) gives Claude that shape over the official
`anthropic` SDK. What it has to translate is what differs between the two APIs:

- **No sampling parameters.** Current Claude models reject `temperature`, so it
  is never sent, and depth is set with `effort` instead — `medium` for drafting,
  `high` for review and judging. One consequence: a Claude judge is pinned by
  model id alone, not also by temperature 0.
- **A refusal or a reply cut off at `max_tokens` raises** instead of returning a
  half-written section that would publish looking finished. Opus requests opt
  into the server-side fallback, which re-runs a declined request on another
  model inside the same call; the ledger bills whichever model actually answered.
- **Thinking is counted.** Opus 5.5 always thinks before answering, and thinking
  bills as output tokens, so the Reviewer's cost is more than its visible text.

**What is and is not verified.** The adapter is tested offline both against a
fake client and against the real SDK over a mock HTTP transport, so the request
bodies are checked byte-for-byte without a paid call — and the whole graph runs
end to end on it. It has been run live **once** (n=1): Datadog Q1 2025 on
2026-12-07, 19 calls, 2m10s, **$0.27 — about seven times the OpenAI runs**, and
the Reviewer took 91% of it, mostly in thinking tokens at `high` effort. The
final draft carried no figure `check_figures` could not trace, and the issues
left open were real and correctly graded (2 major, 5 minor, no blockers). It was
also thin: search found Datadog's Q1 results release but not its numbers, so the
writer declined to state Q1 financials and filled the space with caveats. Every
other figure in this README — costs, call counts, the probe results — was
measured on OpenAI, and stays true as a statement about those runs. Whether Claude produces better
reports is the open question, and `ungrounded_figure_count` (see
[How it works](#how-it-works)) is the measure built to answer it, because it is
the one score no reviewing model sets.

## The web UI

```bash
mas-serve            # http://127.0.0.1:8000
```

Type a company, watch the agents work, read the report. A report takes ~25
seconds, so submitting returns a job id and the page polls -- the same
submit-and-poll shape the distributed broker uses, one layer up. A spinner would
have hidden the pipeline, which is the part worth seeing:

```
Research Agent    9.9s  23 sources -> 10 findings
Planning Agent    5.7s  Executive Summary | Financial Performance | ...
Writer Agent      3.6s  4 of 7 section(s) drafted in parallel; 3 summarising follow
                        [4 in parallel: Market Dynamics, Operational Metrics, ...]
Writer Agent      3.2s  pass 1, 7 section(s) drafted
                        [3 in parallel: Recommendations, Outlook, Executive Summary]
Reviewer Agent    2.4s  changes requested (2 issue(s), 2 unsupported)
```

The branches that ran at once are named, and each agent's time is shown beside
it, because a flat list of steps reads as a sequence -- it hides the fan-out,
which is the one thing a page about orchestration should make obvious. The
numbers make the case on their own: four sections in 3.6s, where one section
alone takes about three.

The page also shows the provenance count and any unresolved reviewer issues
above the report, so a reader sees what is unverified before they read a figure.

Underneath sits the evidence itself: every finding with the sources backing it,
every source as a link, numbered to match the `[n]` markers in the text. The
count alone was a number to be taken on trust — "8 of 9 findings are backed by
a retrieved source" does not say *which* one is not, and a citation nobody can
follow proves nothing. Unsourced findings are marked in place, so the gap is
visible rather than merely counted.

## MCP server

The same pipeline, exposed to an AI agent instead of a person. `mas-mcp` speaks
[MCP](https://modelcontextprotocol.io) over stdio, so a client such as Claude
Desktop can research a company and inspect the evidence itself.

```bash
pip install -e ".[mcp]"      # optional extra; the default install is unchanged
mas-mcp                      # serves on stdio
```

| tool | what it does |
| --- | --- |
| `run_report` | Starts a report, returns a `job_id` immediately. Spends credits. |
| `get_report_status` | Progress and timings; when done, the report, provenance, review verdict and per-agent cost. |
| `get_report_evidence` | Every finding with its sources, unsourced ones marked, numbered to match the `[n]` markers. |
| `list_gallery_reports` | The saved reports. Costs nothing. |
| `get_gallery_report` | One saved report in full. Also readable as the resource `gallery://<slug>`. |

A report takes 25–40s, so `run_report` does not block: it returns a `job_id` and
the caller polls `get_report_status`. Verified end to end over stdio on a real
run — the id came back in 0.39s for a report that took 30.4s. Errors come back structured —
`{code, message, fix}` — because a model cannot act on "that didn't work", and
an error it cannot act on becomes a retry of the identical call.

### Who may call what

The existing `MAS_ACCESS` modes carry over unchanged:

| mode | reading saved reports | `run_report` |
| --- | --- | --- |
| `gallery` (default) | no code | **code required** |
| `locked` | code required | code required |
| `open` | no code | no code |

Like `mas-serve`, the server **refuses to start** in `gallery` or `locked` mode
with no `MAS_ACCESS_CODE` — a deployment that silently exposed the key because
a variable was misspelled is the failure that exists to prevent. Codes are
compared in constant time, and neither the code nor the model API key appears in
any response, error or log.

One thing a person did not need: **a ceiling on spending.** A person clicks
once, an agent can loop, so `run_report` refuses once `MAS_MCP_MAX_JOBS`
reports are in flight (default 2).

### The audit trail

Every call is appended to `mas-mcp-audit.jsonl` (override with `MAS_MCP_AUDIT`),
written off the calling thread so logging never slows a tool:

```json
{"ts": "2026-10-12T23:41:15Z", "request_id": "a3f1c8e20b74", "tool": "run_report",
 "args": {"company": "Datadog", "quarter": "Q1 2025", "access_code": "***"},
 "access_mode": "gallery", "allowed": false, "outcome": "forbidden",
 "reason": "MAS_ACCESS=gallery requires an access code to run a report, which spends API credits."}
```

**Refusals are recorded too.** A success-only log answers what the agent did and
never what it tried, and an agent probing `run_report` without a code is exactly
the thing worth seeing. The access code is masked by name, so a wrong guess is
logged as an event without the guess being written down.

### Connecting a client

```json
{
  "mcpServers": {
    "mas": {
      "command": "/path/to/.venv/bin/mas-mcp",
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-...",
        "MAS_ACCESS": "gallery",
        "MAS_ACCESS_CODE": "your-code",
        "MAS_MCP_AUDIT": "/path/to/mas-mcp-audit.jsonl"
      }
    }
  }
}
```

[`examples/mcp_client_demo.py`](examples/mcp_client_demo.py) does the same thing
in a script — lists the tools, reads a saved report, shows a refusal, and prints
the audit tail. It runs in gallery mode and spends nothing.

## Deploying it

Live at **https://multi-agent-research-k2ag.onrender.com**, deployed from
[`render.yaml`](render.yaml) as a Render Blueprint — the service is described
by the repo rather than by remembered dashboard clicks, and a push to `main`
redeploys it.

One image for every target — Render, Lightsail, EC2, Fargate and Hugging Face
Spaces all run a container and pass a port, so the platform stays a deploy-time
choice rather than something baked into the code:

```bash
docker build -t mas .
docker run -p 7860:7860 \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  -e MAS_ACCESS=gallery -e MAS_ACCESS_CODE=your-code \
  mas
```

[render.yaml](render.yaml) deploys it to Render's free tier: point a Blueprint
at the repo and it asks for the two secrets rather than storing them anywhere.

**The free tier spins down after 15 minutes idle**, and a 30–60 second cold
start is fatal for a link someone clicks once — they see nothing and close the
tab. [A scheduled ping](.github/workflows/keep-warm.yml) keeps it awake. That is
not a workaround: the allowance is 750 instance-hours a month and no month is
longer than 744, so one service staying up fits inside what is already granted.
Set a `DEMO_URL` repository secret to the deployed URL to turn it on.

Hugging Face Spaces needs a PRO plan as of July 2026 — the Docker SDK is no
longer available on free accounts, and new free accounts cannot select CPU
Basic. The image runs there unchanged if you have one.

**Keep it to one instance.** Job state is in-process, so a second replica would
answer polls for jobs it has never heard of. No load balancer, no autoscaling,
no `--workers`. That is a real limit, not an oversight — `SqliteBroker` is the
upgrade path if it ever needs to outlive a process.

**Lambda and anything serverless is out.** A report takes 25–40s on a background
thread and the submit and the first poll are different requests; API Gateway
times out at 29s and nothing guarantees the poll reaches the same container.

### Who may spend the key

A public URL is an open invitation to spend your API credits at ~25 calls a
report. The answer is not to lock the door — a page that shows a stranger
nothing is a worse link than no link — so the default serves **real saved
reports** to everyone and gates only the part that costs money.

| `MAS_ACCESS` | anyone can | a code unlocks |
| --- | --- | --- |
| `gallery` *(default)* | read saved reports, with their evidence and open issues | running a new company |
| `locked` | nothing | everything |
| `open` | run anything | — |

`gallery` and `locked` refuse to start without `MAS_ACCESS_CODE`, rather than
falling back to open: a deployment that exposed the key because a variable was
misspelled is the exact failure the setting exists to prevent.

The saved reports in [gallery/](gallery/) are genuine runs from the final full
eval (2026-12-08, on Claude): three it approved — Shopify, Datadog, Stripe —
and one it did not, Snowflake, shown with the Reviewer's unresolved objections. A gallery
showing only the flattering parts would be a worse advertisement than none.
Each keeps its findings, sources, verdict and total cost; the eval does not
record per-agent timings or a per-agent cost breakdown, so these entries show
no timeline.

## Running it distributed

Section writing can run in separate worker processes instead of threads. No
server required — the queue is a SQLite file, so this works on one laptop or
across machines sharing a path.

```bash
# terminal 1 and 2 — as many workers as you like
mas-worker --queue mas-queue.db

# terminal 3
mas --company "Datadog" --quarter "Q4 2025" --distributed --queue mas-queue.db
```

Each worker logs what it claims, so you can watch a report get split up:

```
worker-A: claimed 'Financial Performance Analysis'
worker-B: claimed 'Executive Summary'
worker-A: claimed 'Growth Drivers'
worker-B: claimed 'Customer Metrics and Growth'
```

**To see the fault tolerance**, kill a worker (`Ctrl+C`, or `taskkill /F /IM
mas-worker.exe`) while it holds a section. Its lease stops being renewed, the
task returns to the queue, and another worker picks it up — the report still
completes. With no worker left running, the orchestrator waits out
`task_timeout` and exits with a clear error rather than hanging.

### The same queue, on Redis

`Broker` is a protocol and there are two implementations of it, which is the
only way that claim means anything. Pass a URL instead of a path and nothing
else changes — `open_broker()` picks the backend, so the orchestrator and the
workers cannot read one `--queue` differently:

```bash
mas-worker --queue redis://localhost:6379/0
mas --company "Datadog" --quarter "Q1 2025" --distributed --queue redis://localhost:6379/0
```

Where SQLite takes a write lock, Redis runs a Lua script: `EVAL` is atomic, so
the read-then-write inside a claim cannot interleave with another worker's.
Every conformance test in `tests/test_broker.py` runs against both backends
unchanged; the Redis ones skip when no server answers, so the suite stays green
offline. Install the client with `pip install -e ".[redis]"` — it is an optional
extra, because `SqliteBroker` is the default precisely so that nothing needs
installing.

`docker-compose.yml` runs the whole thing as separate containers — Redis, an
orchestrator and two workers:

```bash
docker compose up -d redis worker
docker compose run --rm orchestrator --company "Datadog" --quarter "Q1 2025" \
    --distributed --queue redis://redis:6379/0
```

That is the version SQLite cannot demonstrate: two containers with separate
filesystems, splitting one report over a queue that neither of them owns.
**It is still not faster** — broker round-trips cost more than the parallelism
saves. It buys fault tolerance and throughput across many reports.

## Surviving an interrupted run

Workers are recoverable, but the orchestrator holds the research, the outline
and every finished section. `--resume` persists those after each node:

```bash
mas --company "Cloudflare" --quarter "Q4 2025" --resume
# ...killed after research, planning and drafting...

mas --company "Cloudflare" --quarter "Q4 2025" --resume     # same command
# Resuming cloudflare-q4-2025-2026-09-02 — 8 findings; 7 sections planned;
#   7 written — next: reviewer
```

Measured: 22s of work before the kill, 8s to finish on resume — nothing
re-researched, nothing re-drafted. The thread id is derived from company,
quarter and date, so re-running the same command continues that report rather
than quietly starting a second one; `--fresh` forces a new run.

### Useful flags

| Flag | Effect |
| --- | --- |
| `--focus "pricing pressure"` | Extra angle every agent emphasises |
| `--max-revisions 3` | Complete drafts the Reviewer sees before publishing anyway: 2 (the default) is one revision round, 1 publishes the first draft unfixed |
| `--no-search` | Skip web search; rely on model knowledge only |
| `--model` / `--reviewer-model` | Override either model |
| `-v` | Log every agent call |
| `--distributed --queue F` | Farm sections out to `mas-worker` processes |
| `--resume` | Persist progress; re-run the same command to continue |
| `--fresh` | With `--resume`, ignore saved state and start over |

`--quarter` is free-form but must name a year: `Q1 2025`, `FY2024`, `H1 2025`,
`2023-2025` all work; a bare `Q4` is rejected rather than letting the model pick
a year silently.

## How it works

**One shared state, no hidden channels.** Every agent is a function
`ReportState -> partial update` ([state.py](src/mas/state.py)). LangGraph merges
the updates, so no agent mutates another's data. `trace` is annotated with
`operator.add`, which makes it append-only across the whole run.

**Research reads pages, not just snippets.** A search snippet rarely carries
the figures; the first live Claude run found Datadog's Q1 results release by
title, got no numbers from its snippet, and the writer — correctly — declined to
state any Q1 financials. So research now ranks its sources by whether the title
names the company, the period and "results", reads the top six pages
([fetch.py](src/mas/tools/fetch.py), standard library only), and keeps about
2,500 characters per page: the passages with the most figures and mentions of
the company and period, in page order. Only extraction sees those excerpts — the
writer and reviewer, whose prompts go out many times per report, work from the
findings distilled out of them. The fetcher is the one part of the system that
requests URLs on a stranger's behalf, so it refuses any address — including
every redirect hop — that does not resolve to the public internet, which is what
keeps the deployed demo from becoming a proxy into its own host's metadata
endpoint. Verified against the real web without a model: the release page
yielded "$762 million, an increase of 25%", guidance and cash flow, with the
safe-harbour text dropped.

**A quarterly report must state the quarter's revenue, or say why it cannot.**
The first approved report in this project's history contained no Q1 revenue at
all: DuckDuckGo throttled three of five searches, the release never reached the
evidence, and the Reviewer — which checks consistency with the findings, not
completeness against the request — found nothing false and approved. Three
layers now close that. Throttled searches retry with backoff, and the trace says
when any still came back empty, so a report built on two queries no longer looks
like one built on five. Research asks whether it holds a *sourced* revenue
figure for the period; if the company publishes results and it does not, it
searches once more for the release by the title releases use ("Datadog announces
first quarter 2025 financial results"). And a report still missing it is never
approved: when the figure is in the findings but not the draft, that is a major
issue sent to the financial section; when research never found it, no revision
could supply it, so instead of an unanswerable issue it is a disclosed coverage
gap that withholds approval. A private company is exempt — demanding a figure
that is not published is how a writer is taught to invent one.

Live, n=1 each: Datadog Q1 2025 stated "$762 million, up 25% year over year [2]"
in four sections, with margins, cash flow and guidance, every finding sourced;
Stripe said its Q1 revenue "is not publicly reported", labelled every estimate
as one, invented nothing, and was approved. Datadog was not — and why is the
next thing worth knowing. Its only major issues were six figures `check_figures`
could not trace, and all six were derivations written out in the sentence:
"$244 million ÷ $762 million gives a free cash flow margin of about 32%. This is
our calculation." The check's own fix text asks the writer to show its working,
then cannot recognise working once shown.

**Fixed, and measured from both sides.** `check_figures` now accepts a figure
missing from the evidence when the report shows it as arithmetic on figures that
are there. Where the sentence writes the working out — "$9.4 billion ÷ $27.2
billion ≈ 34.6%", "$2.5B + $0.57B + $0.511B ≈ $3.6B" — the figure must be that
calculation's result. Where it only says so in words ("our calculation",
"gives"), a difference, sum, ratio, growth rate, midpoint or applied percentage
on grounded figures close by will do, and a plain change between two adjacent
figures ("up from 30,000: 2,700 more, or roughly 9% growth") needs no words at
all. Operands are never invented figures, count as written, and a restatement
must keep the precision of what it restates.

Accepting arithmetic opens a door, so both sides were measured:
`mas-eval --plant-figures` writes wrong numbers into stored reports one at a
time and counts what the check lets through. The first version of the rule
cleared 31 of the first suite's 36 false flags and looked safe on those reports
— 7% of wrong calculation results let through. On three fresh reports it let
through **27%**: it searched for *any* pair of nearby figures that fitted, and
the fresh reports, written to the new issue text, were dense with worked
arithmetic for a wrong number to coincide with. Checking the working actually
written beside a figure fixed it. Now 4% and 7% of wrong calculation results
get through on the two runs, 0.6% and 2.7% of misquoted sourced figures, and
32 of the 36 false flags stay cleared. A rule tuned on the reports it was built
from looked better than it was, and only new reports showed it.

**Evidence stays attached to claims.** The Research Agent emits `Finding`s
carrying `source_ids` into the source list, and the Research node drops any index
that points past the end — a hallucinated `[7]` never reaches the Writer as a
real footnote. The Reviewer then gets those findings, and the text of the
sources behind them, as its only evidence: a claim stands if a finding backs it
or the source it cites states it, and never on the Reviewer's own knowledge.
That is what makes fact-checking mean something concrete rather than a vibe
check. (Findings alone were the bar until two live runs spent blockers on
details the cited source plainly stated — while the Writer was told to cite
those same sources.)

**The loop is bounded and the exit condition is enforced.** `route_after_review`
([graph.py](src/mas/graph.py#L68)) sends an unapproved draft back to the Writer
until `max_revisions` is hit, then publishes with the open issues listed. The
Reviewer's own `approved` flag drives that exit, so the node overrides an
approval that contradicts its own blocker issues rather than trusting the model
to be self-consistent.

**Revisions are surgical.** `plan_sections` dispatches only the sections with
an issue naming them (plus any report-wide issue naming none). That only holds
if issues name their sections, and two live runs showed they did not: the
mechanical checks raised every issue section-less, so one invented figure sent
all seven sections back; and the Reviewer, being a model, paraphrases headings
("Financial performance analysis" for "Financial Performance"), so its issue
reached no section and a full review was spent on an identical draft. Now
`check_figures` and `check_citations` name the section holding each defect, and
`resolve_section` maps the Reviewer's names onto real headings — exact, then by
case and punctuation, then by shared words, then by spelling — falling back to
report-wide rather than ever dropping an issue. The revise prompt also gained
the provenance and period rules the draft prompt always had: the one pass whose
job is to fix unsupported claims was the one pass not told the rules. An approved
section is never redrafted — it survives because the `sections` reducer merges
branches rather than replacing the map, so a section nobody dispatched simply
stays. A revision pass costs a fraction of a full redraft.

**A citation must say what it is cited for.** "Sourced" used to mean only
that a finding pointed at a source. Reading two approved and two unapproved
reports side by side found an approved Datadog report stating "GAAP operating
income was $230 million, a 24% operating margin" — the real GAAP figures were
$9 million and 1%; $230 million is non-GAAP. The finding cited an earnings-call
transcript whose retrieved text said neither, and every check downstream
trusted the citation: the figure check found the number in the finding, the
Reviewer and the judge checked the draft against the findings. Research now
checks each finding against the text it was shown for the sources it cites
([support.py](src/mas/agents/support.py)): a figure stated by another source
is re-cited to it, a figure no source states makes the finding unsourced, and
a GAAP label the sources never use is marked as such.

**Recollection is never laundered into fact.** This is the failure mode the
architecture invites: the Reviewer fact-checks the draft against the *findings*,
so if research invents a figure, the fact-checker will faithfully approve it. A
live `--no-search` run did exactly that — every number in the report was
fabricated and confidently stated. So a finding with no `source_ids` is rendered
to the model as `UNSOURCED`, the Writer must attribute its figures ("reportedly
$500 billion") instead of asserting them, the Reviewer treats a flatly stated
unsourced figure as a blocker, and every report carries a Provenance footer
counting what is actually backed by a source.

**A report that ships unapproved says so on its face.** The revision budget runs
out and the draft is published with the Reviewer's objections unresolved — which
is the honest behaviour, since more revisions do not converge. What was not
honest was the artifact: a polished document whose Provenance footer read "12 of
12 findings are backed by a retrieved source" while the fact-checker had raised
two blockers against it, visible only as a log line that scrolled past. The
verdict now travels with the report, listing every blocking and major issue left
open, alongside the caveat that review is against the findings and not against
reality. Approval is rare by design; a reader should be told, not left to assume.

**Concurrency is a reducer, not a lock.** Parallel `write_section` branches
each return a single-key dict, and `merge_sections` combines them. No branch can
see or clobber another's work, so there is nothing to synchronise — the same
property that makes revisions surgical. Research queries run through a thread
pool, collected in query order so source indices, and therefore every citation,
stay stable across runs.

**Distribution is a lease, not a handover.** The defining problem of
distributed work is a worker dying while holding a task, so `claim()` leases
rather than hands over: a worker that stops renewing loses the task and it
returns to the queue ([broker.py](src/mas/distributed/broker.py)). On top of
that sit retries with attempt limits, idempotent completion so a late result
from a reclaimed worker cannot overwrite the real one, and lease renewal during
LLM calls so a slow call is not mistaken for a dead process. `SqliteBroker` gets
atomic claims from WAL mode plus `BEGIN IMMEDIATE` — without the immediate
transaction, two workers can read the same pending row and both claim it.

**One graph, two topologies.** With a broker, sections dispatch to worker
processes; without one, they fan out in-process. Both write an identical
`sections` update, so every downstream node is unchanged by the choice — and a
test asserts both paths produce byte-identical reports.

**Task recovery and run recovery are different problems.** A lease returns a
dead worker's *section* to the queue, but the orchestrator holds the research,
the outline and every finished section — killing it used to lose all of that.
`--resume` checkpoints state after every node, so the same command continues
from where it stopped ([checkpoint.py](src/mas/checkpoint.py)). Thread ids are
derived from company, quarter and date rather than random, because a resume key
you cannot reproduce is not a resume key.

**Evals are deterministic first, judged second.** `metrics.py` scores provenance
and grounding as pure functions of the final state — no model, so a number moves
only when the reports do. Seeded-error probes then plant known defects and check
the Reviewer catches them; the first run scored 75%, missing a citation to a
source that did not exist, which is why `check_citations` now verifies indices in
code. `check_figures` extends the same idea to numbers
([figures.py](src/mas/agents/figures.py)): every currency amount, percentage and
magnitude in the draft is parsed and matched against the findings and sources,
and anything appearing in neither is raised as an issue — unless the draft
shows it as arithmetic on figures that do appear. Point a reviewer that
approves everything at the probe suite and the code alone still catches three of
the four planted defects. The evals run the same check over every published
report as `ungrounded_figure_count`: the one score here no model sets, which is
what makes it usable when the thing being compared is the reviewing model
itself — a new Reviewer changes the open-issue count by being stricter or
looser, but cannot change this. The LLM judge covers what neither can reach — redundancy, purpose fit,
specificity — with its known biases controlled: pairwise comparisons run in both
orderings and a flipped verdict is scored as a tie, the rubric states outright
that length is not quality, and the judge is pinned to one model (and to
temperature 0 on OpenAI; Claude accepts no sampling parameters). Its
absolute scores compress at the ceiling, so pairwise deltas are the signal.

**The period is validated, and periods are kept apart.** A live Shopify run
found four different "Q1 2025" revenue figures and wrote a whole section
attributing them to "variations in data interpretation" — when the likelier
explanation was that they described different periods. The system had no model
of time at all. It still has no fiscal calendar (that needs per-company data),
but it now insists the period names a year, tells the agents to treat a period
mismatch as the first explanation for conflicting figures, and warns on the
companies whose fiscal year is known to be offset
([period.py](src/mas/period.py)).

That warning used to go only to the model, which was half a fix. A live NVIDIA
run for "Q1 2025" pulled $26.0bn (fiscal Q1 2025, ending April 2024) and
$44.1bn (calendar Q1 2025) out of the sources and presented both as the same
quarter — both real, both cited, a year apart. The question was ambiguous and
the one party who could have resolved it was never told. The web UI now says so
before the run starts, and suggests the period written the way people write it
("Q1 FY2025" or "Q1 CY2025"). It is advisory: an ambiguous request still runs,
because sometimes ambiguous is what you meant.

**The judge is validated against a person, or its scores are not quoted.**
`mas-label` shows you two reports blind, records which you prefer, then replays
the judge over the same pairs and reports agreement. Below ten labels it refuses
to give a verdict at all, because a high rate over three items is noise. An
unvalidated judge produces numbers that feel rigorous and mean nothing, and this
is the step that usually gets skipped.

**A measure is only trusted once it has failed a test it could not fake.**
`mas-ablate` holds the company fixed and varies the system, with `--no-search`
as a known-bad control: it produces a wholly fabricated report, so any measure
scoring it the same as the real one is broken. That test found the LLM judge
rating a report with zero citations 5/5 on "grounding" and 5 overall, *above*
the properly sourced baseline. The cause was a design error -- the judge was
asked whether claims traced to the evidence while being shown no evidence. Given
the findings and sources it now scores that report 2/5, verified on three
companies. The same test found one of the deterministic metrics inverted too:
`unattributed_figure_count` measures hedging, and a fabricated report hedges
everything.

**Dependencies are injected, not imported.** Models and the search tool arrive
through `Deps` ([deps.py](src/mas/deps.py)), so the test suite runs the entire
graph against a scripted fake with no network and no API key.

## Tests

```bash
pip install -e ".[dev]"     # pytest and httpx; not needed just to run a report
pytest
```

512 tests covering the routing table, the revision loop and which sections it reaches, budget exhaustion,
citation validation, figure grounding, provenance labelling, cost accounting,
both model providers -- including the real Claude SDK over a mock transport --
MCP access modes and audit masking,
fan-out dispatch,
that section drafting genuinely overlaps in time rather than only nominally,
broker conformance -- leases and retries, run against both backends,
crash recovery, checkpoint resume, eval metrics, the
judge's bias controls, the HTTP API, and that every command still imports and
parses — all offline. One test spawns two real subprocesses to prove the
queue coordinates across processes.

## Validating the judge

The LLM judge scores report quality, but nothing makes it right — so it is
checked against you before its numbers are used:

```bash
mas-eval --smoke --judge          # run twice, so there are two versions to compare
mas-label build                   # pair them up
mas-label                         # you pick the better one, blind
mas-label score                   # replay the judge, report agreement
```

Pairs from runs that kept their evidence (2026-12-07 on) let the judge be
checked on grounding as well; older pairs leave grounding out and the score
says so. Twelve such pairs are built in `evals/labels-claude.json`:

```bash
mas-label --labels evals/labels-claude.json         # each report opens in full
mas-label score --labels evals/labels-claude.json   # about 2 judge calls per pair
```

You are never shown which report came from which run, and A/B order is shuffled
— a label that is not blind measures nothing. Below ten labels `mas-label score`
reports "insufficient labels to say" rather than a flattering percentage.

## Layout

```
src/mas/
  state.py              shared state, pydantic schemas, section reducer
  graph.py              node wiring, routing, run_report()
  deps.py               dependency container (models, search, broker)
  config.py             env-backed settings
  llm.py                model factory — the only place a model client is built
  claude.py             Claude behind the agents' two-method model interface
  cli.py                `mas` entry point
  checkpoint.py         durable run state, thread ids, resume
  period.py             reporting-period validation and fiscal hints
  cost.py               per-agent token and dollar accounting
  agents/
    research.py         plans queries, searches, extracts findings
    planning.py         findings -> outline
    writer.py           plan_sections / write_section / assemble
    reviewer.py         fact-checks the draft against the findings
    figures.py          mechanical check: every figure must trace to the evidence
    support.py          a finding's cited source must state it, or it is unsourced
    base.py             structured + free-text LLM calls, prompt rendering
  tools/
    search.py           DuckDuckGo backend + null backend
    fetch.py            reads the top source pages; refuses non-public addresses
  evals/
    metrics.py          deterministic scores from a finished state
    label.py            human label collection and judge agreement
    ablate.py           one company, several configurations
    seeded.py           planted-defect probes + clean control
    planted.py          wrong figures planted in stored reports: what the check lets through
    judge.py            LLM-as-judge with position/verbosity bias controls
    cases.py            the case set, spanning evidence coverage
    runner.py           suite execution, baselines, diffing
    cli.py              `mas-eval` entry point
    label_cli.py        `mas-label` entry point
    ablate_cli.py       `mas-ablate` entry point
  web/
    app.py              FastAPI submit-and-poll API
    access.py           who may spend the key: gallery / locked / open
    gallery.py          saved reports served to visitors without a code
    jobs.py             in-process job store, progress per agent
    index.html          the page
    cli.py              `mas-serve` entry point
  mcp/
    server.py           MCP tools over the pipeline; structured errors
    audit.py            append-only JSONL record of every tool call
    cli.py              `mas-mcp` entry point (stdio)
  distributed/
    broker.py           Broker protocol, Task lifecycle, lease semantics
    sqlite_broker.py    single-file queue: WAL + BEGIN IMMEDIATE claims
    redis_broker.py     the same contract over Redis: atomic claims via Lua
    worker.py           claim -> write -> complete loop, lease renewal
    cli.py              `mas-worker` entry point

tests/
  conftest.py           scripted fake model, Deps builder, writer-pass helper
  test_state.py         state construction, issue severity
  test_routing.py       the revise/publish decision table
  test_agents.py        per-agent behaviour with fakes
  test_provenance.py    unsourced findings never read as verified fact
  test_access.py        access modes, the code check, misconfiguration
  test_figures.py       figure parsing, rounding tolerance, what must not flag, shown arithmetic
  test_support.py       citations that do not state the finding, GAAP labels
  test_cost.py          pricing, per-agent tallies, what an unpriced model must not claim
  test_claude.py        provider choice, the Claude adapter, the real SDK's requests
  test_review_footer.py published verdict, idempotent stamping, metric isolation
  test_cli_output.py    severity and model text survive rich markup
  test_graph.py         full graph end to end, fan-out, revision loop
  test_broker.py        Broker conformance suite: every backend, same guarantees
  test_distributed.py   workers, crash recovery, two real subprocesses
  test_search.py        backend selection, graceful failure
  test_fetch.py         page reading, excerpts, the address guard, failure is harmless
  test_revision.py      issues reach their sections; resolved headings; revise prompt rules
  test_coverage.py      failed searches shown, the follow-up for revenue, gaps block approval
  test_checkpoint.py    resume skips completed work
  test_evals.py         metric determinism, aggregation, probes
  test_judge.py         position-bias control, judge validation
  test_period.py        period validation, fiscal hints, trace accuracy
  test_entrypoints.py   every module imports, every command parses
  test_web.py           the API end to end, offline
  test_mcp.py           MCP access modes, structured errors, audit masking
```

Seven commands are installed: **`mas`** runs a report, **`mas-worker`** runs a
worker that writes sections from the queue, **`mas-eval`** scores the pipeline
against a stored baseline, **`mas-label`** collects human labels to validate the
judge, **`mas-ablate`** varies the system instead of the company, **`mas-serve`**
runs the web UI, and **`mas-mcp`** serves the same pipeline to an AI agent over
MCP.

## What a run costs

Every run prints this, measured rather than estimated — tokens come off each
response and are tallied per agent:

```
Cost
  Reviewer Agent   2 call(s)    9,446 in     747 out    $0.0311
  Writer Agent    13 call(s)   33,448 in   3,720 out    $0.0072
  Research Agent   2 call(s)    2,242 in     462 out    $0.0006
  Planning Agent   1 call(s)      821 in     708 out    $0.0005
  ----------------------------------------------------------
  total           18 call(s)   45,957 in   5,637 out    $0.0395
```

That is a real Confluent Q2 2025 run, on OpenAI. **The Reviewer made 2 of the 18 calls and
spent 79% of the money**, because review is the one step on
the stronger model and gpt-4o costs roughly 16x gpt-4o-mini per token. Counting
calls would have told you the opposite of where the money goes, which is the
reason this is measured.

On Claude the shape should hold — Opus 5.5 reviews at $4 / $20 per million
tokens against Haiku 5.5's $0.10 / $0.50 for drafting — and the first live
Claude run bore it out harder than the price table predicted: the Reviewer took
91% of a $0.27 run, because Opus's thinking at `high` effort bills as output
(8,261 output tokens over 2 calls). `MAS_REVIEWER_EFFORT=medium` or a Sonnet
reviewer are the levers, and neither has been measured yet.

Concurrency cuts wall-clock time, not cost — the same calls are made, just at
once. `--max-revisions 1` and `--no-search` cut a run further.

A model missing from the price table in `cost.py` reports its tokens and says
the cost is unknown, rather than quietly contributing $0.00. Prices were
checked against OpenAI's published pricing on 2026-09-24 and Anthropic's on
2026-12-07; they will go stale,
and the table says when it was last verified.

In `--distributed` mode the drafting happens in worker processes with their own
tallies, so the orchestrator's total under-reports and says so.

`mas-eval` costs more: the full 12-case suite is ~12 reports plus 5 probe calls,
so start with `--probes-only` (5 calls) or `--smoke` (2 cases). `--judge` adds
one call per case.

**What the eval scores, and what it used to miss.** It now runs each report the
way the CLI and web ship it — two reviews, one revision round. Every stored
result before 2026-12-07 ran at `--max-revisions 1`, so "0 of 12 approved" was
a first-draft score: no report in the main suite ever got the chance to fix
what the Reviewer raised, and the revision loop was invisible to it. Each
result now records its setting, and the baseline diff refuses to call a change
of setting an improvement — inferring it from `revisions_used` for older files,
which did not record it.

Each result also keeps the evidence behind every draft — findings, sources,
search health — because a new measure is only as useful as the old runs it can
rescore, and `ungrounded_figure_count` could not rescore any of them: drafts
were stored, the findings they were checked against were not.

And four cases are now scored **against reality**: `revenue_correct` asks
whether the report states the quarter's actual revenue, taken from each
company's own income statement (Shopify, Datadog, Airbnb, Confluent). Every
other measure compares a report with its own findings, which a report can
satisfy while stating the wrong number consistently. The five offset-fiscal
companies (NVIDIA, Microsoft, Snowflake, Zscaler, Braze) used to be asked for
"Q4 2025", which names two quarters for them, and live runs stumbled on it.
They now ask for "Q4 FY2025", so each has one right answer; their ground truth
is still to be added from the filings.

**The first full suite on Claude** (2026-12-07; 12 cases, two reviews each,
$3.05, the Reviewer 91% of it): every finding sourced, 59 citations per report
against the GPT baseline's 27, revenue correct in all 4 ground-truth cases, no
coverage gaps, all four planted probe defects caught with no false alarm, and 1
of 12 approved (Databricks). It is not a like-for-like comparison — the GPT
baseline scored first drafts — and it is one run per company. Its 36
ungrounded figures, read by hand, were all correct arithmetic, which is what
led to the derivation fix above.

**The final full suite** (2026-12-08, `evals/eval-20261208T095601Z.json`,
$2.92): 12 of 12 reports, **6 approved** (Shopify, Datadog, Zscaler,
Confluent, Stripe, Databricks) against 1 the day before, an average of one
flagged figure per report against three, and the citation check firing on two
findings. Revenue matched the filings in 3 of 4: Confluent's report fell back
to Q4 2024 figures and was approved anyway, because research judged a company
under acquisition not to publish results and so skipped the completeness
check. Two of the four probes could not run when the API credit ran out; rerun
alone afterwards, all four were caught with no false alarm, including the
unsourced-figure probe that the Reviewer's new acceptance of cited source text
might have weakened. Approval is not the same as quality — see the human
labels below — and five cases now ask for "Q4 FY2025", so this run is not a
like-for-like comparison with the day before.

**Checked against a person.** Eleven pairs of Claude reports were labelled by
hand, blind to run and approval, then the judge replayed them
(`mas-label score`, $2.19): it agreed on 7 of 11, and on the six fully blind
pairs it never picked the opposite report — two were ties because it changed
its verdict when the order was swapped, which the position-bias control
records as a tie. Both outright disagreements were on pairs the labeller had
seen discussed beforehand; one was the judge preferring the report that called
a non-GAAP margin GAAP, the error it cannot see because it trusts the
findings. n=11, one labeller: a first measurement, not a validation.

**Four live runs of the three cases it flagged most** (NVIDIA, Datadog, Braze;
$0.71–0.85 each) then tracked the fix: figures flagged 23 → 6 → 5 → 3, and the
last three were correct arithmetic the check then learned to read ("$8.0
million − (−$21.56 million)"). What still blocks approval there is real: one
NVIDIA draft said Data Center revenue sits outside the company total, one
Datadog draft asserted something about market definitions that no source
states. Braze was then blocked only by shares stated without working, so the
Writer's rules now say what the check accepts — a calculated figure carries its
working — and the next Braze report was approved with no open issues: the first
approval of a public company in the eval. That run was contaminated — the
rule's example quoted Braze's own figures — so the example now uses made-up
numbers, and the next Datadog report was approved too: no open issues, revenue
right, 14 calculations shown. Two approvals, one run each: evidence the rule
works, not yet a rate.
