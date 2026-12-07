"""LLM access, isolated behind one factory so the graph can be tested offline.

Agents never construct a model client. They receive a chat model through
`Deps`, which means tests can hand them a stub with no network access -- and
which is why adding a second provider changed this file and nothing upstream.

Two providers sit behind the factory. Each model name picks its own
(`config.provider_for`), so a run can mix them: Claude drafting and reviewing
with a GPT judge is a configuration, not a code change.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from .config import Settings, provider_for


@runtime_checkable
class ChatModel(Protocol):
    """The slice of the LangChain chat-model interface the agents actually use."""

    def invoke(self, input, **kwargs): ...

    def with_structured_output(self, schema: type[BaseModel], **kwargs): ...


class MissingAPIKey(RuntimeError):
    """Raised when a real model is requested without credentials configured."""


def _role(settings: Settings, role: str) -> tuple[str, float, str]:
    """(model, temperature, effort) for one role.

    'reviewer' gets the stronger model; 'judge' gets a pinned model so eval
    scores move only when the reports do -- at temperature 0 on OpenAI, by
    model id alone on Claude, which accepts no sampling parameters.
    """
    if role == "reviewer":
        return settings.reviewer_model, settings.temperature, settings.reviewer_effort
    if role == "judge":
        return settings.judge_model, settings.judge_temperature, settings.judge_effort
    return settings.model, settings.temperature, settings.effort


def _anthropic_credentials() -> bool:
    """Whether the Anthropic SDK has anything to authenticate with.

    An API key is the usual answer, but `ant auth login` stores a profile the
    SDK reads with no environment variable set, so that counts too.
    """
    if any(os.getenv(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


def build_chat_model(settings: Settings, role: str = "default") -> ChatModel:
    """Return a chat model for `role`, from whichever provider its model names."""
    model, temperature, effort = _role(settings, role)

    if provider_for(model) == "anthropic":
        if not _anthropic_credentials():
            raise MissingAPIKey(
                f"{model} needs ANTHROPIC_API_KEY. Add it to .env (create one in the "
                f"Claude Console at platform.claude.com), or set MAS_PROVIDER=openai."
            )
        from .claude import ClaudeChatModel

        return ClaudeChatModel(
            model, effort=effort, timeout=settings.request_timeout,
            max_retries=settings.max_retries,
        )

    if not os.getenv("OPENAI_API_KEY"):
        raise MissingAPIKey(
            f"{model} needs OPENAI_API_KEY. Add it to .env, or set MAS_PROVIDER=anthropic."
        )

    from langchain_openai import ChatOpenAI  # imported lazily: keeps tests import-light

    return ChatOpenAI(
        model=model,
        temperature=temperature,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
    )
