"""The Claude path: provider selection, the SDK adapter, and the graph running on it.

All offline. The adapter is handed a fake SDK client that records each request
and answers with scripted responses, so what is tested is exactly what this
project controls -- the request it builds and how it reads the reply -- and
never the network.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mas.agents.base import ask, ask_text
from mas.claude import (
    FALLBACK_BETA,
    MAX_TOKENS,
    ClaudeChatModel,
    ClaudeOutputError,
    ClaudeRefused,
    Reply,
    split_messages,
)
from mas.config import Settings, provider_for
from mas.cost import Ledger, price_for
from mas.llm import MissingAPIKey, build_chat_model
from mas.state import Outline, Review, Section

MESSAGES = [
    {"role": "system", "content": "You are a fact-checker."},
    {"role": "user", "content": "Check this draft."},
]


# ----------------------------------------------------------------- fakes


def _response(text="", *, model="claude-haiku-5-5", stop="end_turn", parsed=None,
              usage=(120, 30), category=None, thinking=False):
    content = [SimpleNamespace(type="thinking", thinking="")] if thinking else []
    content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=content,
        model=model,
        stop_reason=stop,
        stop_details=SimpleNamespace(category=category) if stop == "refusal" else None,
        usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1]),
        parsed_output=parsed,
    )


class FakeMessages:
    """Stands in for `client.beta.messages`: records requests, replays answers."""

    def __init__(self, create=None, parse=None):
        self.requests: list[tuple[str, dict]] = []
        self._create = create or (lambda kw: _response("drafted section", model=kw["model"]))
        self._parse = parse

    def create(self, **kwargs):
        self.requests.append(("create", kwargs))
        return self._create(kwargs)

    def parse(self, **kwargs):
        self.requests.append(("parse", kwargs))
        return self._parse(kwargs)


def _client(**handlers):
    messages = FakeMessages(**handlers)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def _settings(**overrides) -> Settings:
    # _env_file=None: the developer's own .env must not decide what a test sees.
    return Settings(_env_file=None, **overrides)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """No provider credentials and no MAS_ overrides from the real environment."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                "OPENAI_API_KEY", "MAS_PROVIDER", "MAS_MODEL", "MAS_REVIEWER_MODEL",
                "MAS_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no `ant auth login` profile either
    return monkeypatch


# ------------------------------------------------------- choosing a provider


def test_a_model_names_its_own_provider():
    assert provider_for("claude-opus-5-5") == "anthropic"
    assert provider_for(" Claude-Haiku-5-5") == "anthropic"
    assert provider_for("gpt-4o-mini") == "openai"


def test_claude_is_the_default_and_each_role_gets_its_tier(clean_env):
    s = _settings()
    assert s.provider == "anthropic"
    assert (s.model, s.reviewer_model, s.judge_model) == (
        "claude-haiku-5-5", "claude-opus-5-5", "claude-opus-5-5",
    )


def test_openai_keeps_exactly_the_setup_it_had(clean_env):
    s = _settings(provider="openai")
    assert (s.model, s.reviewer_model, s.judge_model) == (
        "gpt-4o-mini", "gpt-4o", "gpt-4o-2024-11-20",
    )


def test_an_explicit_model_wins_over_the_provider_default(clean_env):
    """Which is also how one run mixes providers: a Claude pipeline, a GPT judge."""
    s = _settings(judge_model="gpt-4o-2024-11-20")
    assert s.model == "claude-haiku-5-5"
    assert s.judge_model == "gpt-4o-2024-11-20"


def test_an_unknown_provider_is_refused_rather_than_guessed(clean_env):
    with pytest.raises(ValueError, match="MAS_PROVIDER"):
        _settings(provider="gemini")


def test_a_missing_claude_key_names_the_key_it_needs(clean_env):
    with pytest.raises(MissingAPIKey, match="ANTHROPIC_API_KEY"):
        build_chat_model(_settings())


def test_a_missing_openai_key_names_the_key_it_needs(clean_env):
    with pytest.raises(MissingAPIKey, match="OPENAI_API_KEY"):
        build_chat_model(_settings(provider="openai"))


def test_each_role_is_built_with_its_own_model_and_effort(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    s = _settings()
    writer, reviewer = build_chat_model(s), build_chat_model(s, "reviewer")
    assert isinstance(writer, ClaudeChatModel)
    assert (writer.model, writer.effort) == ("claude-haiku-5-5", "medium")
    assert (reviewer.model, reviewer.effort) == ("claude-opus-5-5", "high")


def test_a_mixed_run_asks_each_provider_for_its_own_key(clean_env):
    """A Claude pipeline with a GPT judge needs the OpenAI key only for the judge."""
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    s = _settings(judge_model="gpt-4o-2024-11-20")
    assert isinstance(build_chat_model(s, "reviewer"), ClaudeChatModel)
    with pytest.raises(MissingAPIKey, match="OPENAI_API_KEY"):
        build_chat_model(s, "judge")


# ------------------------------------------------------- the request it builds


def test_the_system_prompt_travels_as_a_parameter_not_a_message():
    system, rest = split_messages(MESSAGES)
    assert system == "You are a fact-checker."
    assert rest == [{"role": "user", "content": "Check this draft."}]


def test_a_request_carries_effort_and_never_a_temperature():
    """Current Claude models answer a sampling parameter with a 400."""
    client, messages = _client()
    ClaudeChatModel("claude-haiku-5-5", effort="medium", client=client).invoke(MESSAGES)

    _, request = messages.requests[0]
    assert request["model"] == "claude-haiku-5-5"
    assert request["system"] == "You are a fact-checker."
    assert request["output_config"] == {"effort": "medium"}
    assert request["max_tokens"] == MAX_TOKENS
    assert not {"temperature", "top_p", "top_k"} & request.keys()


def test_an_empty_effort_is_not_sent():
    client, messages = _client()
    ClaudeChatModel("claude-haiku-4-5", effort="", client=client).invoke(MESSAGES)
    assert "output_config" not in messages.requests[0][1]


def test_only_models_that_support_it_ask_for_a_fallback():
    client, messages = _client()
    ClaudeChatModel("claude-opus-5-5", client=client).invoke(MESSAGES)
    ClaudeChatModel("claude-haiku-5-5", client=client).invoke(MESSAGES)

    opus, haiku = (r for _, r in messages.requests)
    assert opus["betas"] == [FALLBACK_BETA] and opus["fallbacks"] == "default"
    assert "fallbacks" not in haiku and "betas" not in haiku


# ------------------------------------------------------- reading the reply


def test_text_is_read_past_the_thinking_blocks():
    client, _ = _client(create=lambda kw: _response("the section", thinking=True))
    reply = ClaudeChatModel("claude-haiku-5-5", client=client).invoke(MESSAGES)
    assert isinstance(reply, Reply)
    assert reply.content == "the section"


def test_a_refusal_raises_with_its_category():
    client, _ = _client(create=lambda kw: _response("", stop="refusal", category="cyber"))
    with pytest.raises(ClaudeRefused, match="cyber"):
        ClaudeChatModel("claude-haiku-5-5", client=client).invoke(MESSAGES)


def test_a_truncated_reply_is_never_returned_as_finished():
    """A section cut off at max_tokens would publish looking complete."""
    client, _ = _client(create=lambda kw: _response("half a sent", stop="max_tokens"))
    with pytest.raises(ClaudeOutputError, match="max_tokens"):
        ClaudeChatModel("claude-haiku-5-5", client=client).invoke(MESSAGES)


def test_structured_output_returns_the_schema_and_the_raw_usage():
    review = Review(approved=True, summary="fine")
    client, messages = _client(parse=lambda kw: _response(review.model_dump_json(), parsed=review))
    model = ClaudeChatModel("claude-opus-5-5", client=client)

    out = model.with_structured_output(Review, include_raw=True).invoke(MESSAGES)
    assert out["parsed"] is review
    assert out["parsing_error"] is None
    assert out["raw"].usage_metadata == {"input_tokens": 120, "output_tokens": 30}
    assert messages.requests[0][1]["output_format"] is Review


def test_a_reply_that_does_not_fit_the_schema_is_a_parsing_error():
    """The SDK validates before the stop reason can be read; the error must say so."""
    def parse(kw):
        Review.model_validate_json("I can't help with that.")  # raises ValidationError

    client, _ = _client(parse=parse)
    model = ClaudeChatModel("claude-opus-5-5", client=client)
    with pytest.raises(ClaudeOutputError, match="does not match Review"):
        ask(model, Review, "s", "u")


def test_no_parsed_object_is_an_error_not_a_none():
    client, _ = _client(parse=lambda kw: _response("", parsed=None))
    with pytest.raises(ClaudeOutputError, match="no Review"):
        ClaudeChatModel("claude-opus-5-5", client=client).with_structured_output(Review).invoke(MESSAGES)


def test_spend_is_metered_at_claude_prices():
    review = Review(approved=True)
    client, _ = _client(
        # Output tokens on Haiku: a million *prompt* tokens would cross its
        # 100K price tier and, correctly, leave the total unpriced.
        create=lambda kw: _response("text", model=kw["model"], usage=(0, 1_000_000)),
        parse=lambda kw: _response("{}", model=kw["model"], parsed=review, usage=(1_000_000, 0)),
    )
    ledger = Ledger()
    ask_text(ClaudeChatModel("claude-haiku-5-5", client=client), "s", "u", meter=ledger.meter("Writer Agent"))
    ask(ClaudeChatModel("claude-opus-5-5", client=client), Review, "s", "u", meter=ledger.meter("Reviewer Agent"))

    spend = ledger.by_agent()
    assert spend["Writer Agent"].cost_usd == pytest.approx(0.50)
    assert spend["Reviewer Agent"].cost_usd == pytest.approx(4.00)
    assert ledger.total().priced


def test_a_fallback_is_billed_as_the_model_that_actually_answered():
    client, _ = _client(create=lambda kw: _response("text", model="claude-opus-4-8"))
    ledger = Ledger()
    ask_text(ClaudeChatModel("claude-opus-5-5", client=client), "s", "u", meter=ledger.meter("Writer Agent"))
    assert ledger.unpriced_models() == set()
    assert ledger.total().cost_usd == pytest.approx((120 * 5 + 30 * 25) / 1_000_000)


# ------------------------------------------------------- the whole graph


def test_the_whole_graph_runs_on_claude_with_no_agent_changed():
    """The claim the adapter exists for: same nodes, same edges, other provider."""
    from mas.agents.research import _Findings, _Queries
    from mas.deps import Deps
    from mas.graph import run_report

    outline = Outline(title="Acme — Q1 2025", sections=[
        Section(heading="Financial Performance", purpose="p"),
        Section(heading="Executive Summary", purpose="p", synthesises=True),
    ])
    answers = {
        "_Queries": _Queries(queries=["acme q1 2025"]),
        "_Findings": _Findings(findings=[]),
        "Outline": outline,
        "Review": Review(approved=True, summary="ok"),
    }
    client, messages = _client(
        create=lambda kw: _response("A drafted section.", model=kw["model"]),
        parse=lambda kw: _response("{}", model=kw["model"], parsed=answers[kw["output_format"].__name__]),
    )
    deps = Deps(
        settings=_settings(search_backend="none"),
        writer_llm=ClaudeChatModel("claude-haiku-5-5", client=client),
        reviewer_llm=ClaudeChatModel("claude-opus-5-5", client=client),
        search=lambda q, n=5: [],
    )

    state = run_report(deps, "Acme", "Q1 2025")

    assert "## Financial Performance\n\nA drafted section." in state["draft"]
    assert state["review"].approved
    assert {"claude-haiku-5-5", "claude-opus-5-5"} == {r["model"] for _, r in messages.requests}
    assert set(deps.ledger.by_agent()) == {
        "Research Agent", "Planning Agent", "Writer Agent", "Reviewer Agent",
    }
    assert deps.ledger.total().priced


def test_claude_prices_match_the_published_table():
    """Longest prefix wins: opus-5-5 must not be charged at opus-5's higher rate."""
    assert price_for("claude-haiku-5-5") == (0.10, 0.50)
    assert price_for("claude-opus-5-5") == (4.00, 20.00)
    assert price_for("claude-opus-5") == (5.00, 25.00)
    assert price_for("claude-sonnet-5-5") == price_for("claude-sonnet-5") == (2.00, 10.00)


def test_the_real_sdk_builds_the_request_we_intend():
    """The fakes above prove our logic; this proves the SDK accepts our arguments.

    The real `anthropic` client runs against a mock HTTP transport, so a renamed
    parameter or a changed shape fails here, offline, instead of on a paid call.
    """
    import json

    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append((request.headers.get("anthropic-beta"), body))
        structured = "format" in body.get("output_config", {})
        text = Review(approved=True).model_dump_json() if structured else "A section."
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })

    client = anthropic.Anthropic(
        api_key="sk-ant-test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    assert ClaudeChatModel("claude-haiku-5-5", client=client).invoke(MESSAGES).content == "A section."
    review = ClaudeChatModel("claude-opus-5-5", effort="high", client=client) \
        .with_structured_output(Review).invoke(MESSAGES)
    assert review.approved

    (haiku_beta, haiku), (opus_beta, opus) = sent
    assert haiku_beta is None and haiku["system"] == "You are a fact-checker."
    assert not {"temperature", "fallbacks"} & haiku.keys()
    assert opus_beta == FALLBACK_BETA and opus["fallbacks"] == "default"
    assert opus["output_config"]["effort"] == "high"
    assert opus["output_config"]["format"]["type"] == "json_schema"
