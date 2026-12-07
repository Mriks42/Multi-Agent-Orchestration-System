"""Claude, behind the two methods the agents already call.

Every agent talks to a model through `invoke` (free text) and
`with_structured_output(schema).invoke` (a validated pydantic object) -- the
`ChatModel` protocol in `llm.py`. This adapter gives Claude that shape over the
official `anthropic` SDK, so no agent, node or edge changes with the provider.

What it has to translate, and why each matters:

* **Messages.** Agents send `[{"role": "system", ...}, {"role": "user", ...}]`.
  Claude takes the system prompt as a separate parameter, not as a message.
* **Structured output.** `messages.parse` turns the pydantic schema into
  constrained decoding and validates the reply against the same schema.
* **Usage.** `base._meter` reads `usage_metadata` and
  `response_metadata["model_name"]` off the raw reply, the attribute names the
  OpenAI path already produces. `Reply` carries the same names, so the cost
  ledger needs no provider branch. Thinking tokens bill as output and arrive
  inside `output_tokens`, so they are counted, not hidden.
* **Sampling.** Current Claude models reject `temperature` outright, so it is
  never sent. Depth is set with `effort` instead.
* **Failure.** A refusal or a reply cut off at `max_tokens` raises rather than
  returning a half-written section that would read as finished.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pydantic

log = logging.getLogger(__name__)

# Non-streaming requests stay at this ceiling so a call cannot outlive the
# SDK's HTTP timeout. Thinking spends from it too, which is why it is far
# above the few hundred words a section or a review actually needs.
MAX_TOKENS = 16_000

# Models that accept the server-side fallback: when one declines a request, the
# API re-runs it on another model inside the same call instead of returning a
# refusal. "default" routes by the decline's category, so no model list needs
# maintaining here. Market research should not trip it; this is insurance.
FALLBACK_MODELS = (
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeRefused(RuntimeError):
    """Claude declined the request, and no fallback model answered it either."""


class ClaudeOutputError(RuntimeError):
    """Claude's reply was truncated, empty, or did not match the schema."""


@dataclass
class Reply:
    """A finished reply, carrying usage under the names `base._meter` reads."""

    content: str
    usage_metadata: dict = field(default_factory=dict)
    response_metadata: dict = field(default_factory=dict)


def supports_fallback(model: str) -> bool:
    # Exact match, not prefix: "claude-opus-5" must not claim "claude-opus-5-5"'s
    # support or the reverse, and an unknown variant should simply go without.
    return model in FALLBACK_MODELS


def split_messages(messages) -> tuple[str, list[dict]]:
    """Separate the system prompt from the conversation, as Claude expects."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    return system, rest


def _reply(response) -> Reply:
    text = "".join(block.text for block in response.content if block.type == "text")
    return Reply(
        content=text,
        usage_metadata={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
        # The model that actually answered, which after a fallback is not the
        # one requested -- so the ledger prices what was really used.
        response_metadata={"model_name": response.model, "stop_reason": response.stop_reason},
    )


def _check(response) -> None:
    """Raise on the two endings that must never pass as a finished answer."""
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        raise ClaudeRefused(
            f"{response.model} declined the request (category: {category or 'unspecified'})."
        )
    if response.stop_reason == "max_tokens":
        raise ClaudeOutputError(
            f"{response.model} hit max_tokens={MAX_TOKENS} before finishing; the reply "
            "is incomplete and was discarded rather than published half-written."
        )


class ClaudeChatModel:
    """The `ChatModel` protocol over the Anthropic SDK."""

    def __init__(self, model: str, effort: str = "medium", client=None,
                 timeout: float = 180.0, max_retries: int = 3):
        if client is None:
            import anthropic  # lazy, like ChatOpenAI in llm.py: keeps imports light

            client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)
        self.client = client
        self.model = model
        self.effort = effort

    def _request(self, messages, **extra) -> dict:
        system, rest = split_messages(messages)
        kwargs: dict = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": rest, **extra}
        if system:
            kwargs["system"] = system
        if self.effort:  # empty disables it, for older models that reject effort
            kwargs["output_config"] = {"effort": self.effort}
        if supports_fallback(self.model):
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def invoke(self, messages, **kwargs) -> Reply:
        response = self.client.beta.messages.create(**self._request(messages))
        _check(response)
        return _reply(response)

    def with_structured_output(self, schema: type[pydantic.BaseModel], include_raw: bool = False,
                               **kwargs) -> "_Structured":
        return _Structured(self, schema, include_raw)


class _Structured:
    """What `with_structured_output` returns: an object with `.invoke()`.

    Returns `{"raw", "parsed", "parsing_error"}` when `include_raw` is set,
    which is the shape `base.ask` unpacks to reach the token usage.
    """

    def __init__(self, model: ClaudeChatModel, schema, include_raw: bool):
        self.model = model
        self.schema = schema
        self.include_raw = include_raw

    def invoke(self, messages, **kwargs):
        try:
            response = self.model.client.beta.messages.parse(
                **self.model._request(messages), output_format=self.schema
            )
        except pydantic.ValidationError as exc:
            # The SDK validates while parsing, before the stop reason can be
            # read -- so a refusal or a truncated reply surfaces here, as text
            # that is not the schema's JSON. Name the likely causes.
            error = ClaudeOutputError(
                f"{self.model.model} returned output that does not match "
                f"{self.schema.__name__} (usually a refusal or a reply cut off at "
                f"max_tokens): {exc.error_count()} validation error(s)."
            )
            if self.include_raw:
                return {"raw": None, "parsed": None, "parsing_error": error}
            raise error from exc

        _check(response)
        parsed = response.parsed_output
        if parsed is None:
            raise ClaudeOutputError(
                f"{self.model.model} returned no {self.schema.__name__} "
                f"(stop reason: {response.stop_reason})."
            )
        if self.include_raw:
            return {"raw": _reply(response), "parsed": parsed, "parsing_error": None}
        return parsed
