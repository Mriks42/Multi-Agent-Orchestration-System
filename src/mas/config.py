"""Runtime configuration, read from the environment or a local .env file."""

from __future__ import annotations

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The models each provider supplies by default: a cheap model for the
# high-volume drafting, a stronger one for review, and a judge for the evals.
# Any of them can still be set explicitly, and an explicit model always wins --
# which is also how a run mixes providers (a Claude pipeline with a GPT judge).
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "anthropic": {
        "model": "claude-haiku-5-5",
        "reviewer_model": "claude-opus-5-5",
        "judge_model": "claude-opus-5-5",
    },
    "openai": {
        "model": "gpt-4o-mini",
        "reviewer_model": "gpt-4o",
        # Pinned to an explicit snapshot: a judge that changes under you turns
        # a prompt regression into an unattributable score move.
        "judge_model": "gpt-4o-2024-11-20",
    },
}


def provider_for(model: str) -> str:
    """Which provider serves a model, read off its name.

    Per model rather than per run, so the writer, reviewer and judge can come
    from different providers without a second setting to keep in step.
    """
    return "anthropic" if model.strip().lower().startswith("claude") else "openai"


class Settings(BaseSettings):
    """All tunables for a run. Every field can be overridden by an env var."""

    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="MAS_", extra="ignore", protected_namespaces=()
    )

    provider: str = "anthropic"
    """Which provider's default models to use: "anthropic" or "openai"."""

    # Empty means "the provider's default" -- filled in by `_fill_models`.
    model: str = ""
    reviewer_model: str = ""
    judge_model: str = ""

    temperature: float = 0.3
    judge_temperature: float = 0.0
    """OpenAI models only. Current Claude models reject sampling parameters
    outright, so on Claude the judge is pinned by model id alone."""

    effort: str = "medium"
    reviewer_effort: str = "high"
    judge_effort: str = "high"
    """Claude models only: how hard the model thinks before answering. Review
    and judging are the judgement-heavy steps, so they get more of it."""

    max_revisions: int = 2
    """How many complete drafts the Reviewer sees before we ship -- so 2 means
    one revision. The name predates the semantics; see `route_after_review`."""

    search_backend: str = "duckduckgo"
    search_results: int = 5

    fetch_pages: int = 6
    """How many of the most promising sources to read in full; 0 reads none.
    A snippet rarely carries the figures -- the page usually does."""

    fetch_timeout: float = 8.0
    excerpt_chars: int = 2500
    """How much of each page reaches the research prompt: the passages with
    the most figures and mentions of the company and period."""

    request_timeout: float = 180.0
    """Generous because thinking models take longer to answer than the old
    budget allowed; a fact-check of a full draft can run past 90s."""

    max_retries: int = 3

    # Distributed execution
    broker_path: str = "mas-queue.db"
    """SQLite file backing the task queue when workers are used."""

    task_timeout: float = 600.0
    """How long the orchestrator waits for workers to finish a pass."""

    lease_seconds: float = 90.0
    """A claimed task is reclaimed if its worker stops renewing for this long."""

    max_attempts: int = 3

    @model_validator(mode="after")
    def _fill_models(self) -> "Settings":
        self.provider = self.provider.strip().lower()
        if self.provider not in PROVIDER_DEFAULTS:
            raise ValueError(
                f"MAS_PROVIDER={self.provider!r} is not one of "
                f"{', '.join(PROVIDER_DEFAULTS)}."
            )
        for field, default in PROVIDER_DEFAULTS[self.provider].items():
            if not getattr(self, field).strip():
                setattr(self, field, default)
        return self


def load_settings(**overrides) -> Settings:
    """Load settings, applying explicit keyword overrides last."""
    return Settings(**{k: v for k, v in overrides.items() if v is not None})
